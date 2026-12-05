"""Hardware gate 2 for MOMO v7nw: three adapters resident on ONE multi-adapter trainer (K = 3), real AHC groups.

    python -m tpu.momo.canary.canary_trainer_k3 --spec ahc-b1-v7nw-train.json --model gemma \
        --trainer-url http://HOST:24802 --groups DIR_WITH_STREAM_PICKLES --out /tmp/canary-k3-gemma \
        [--import NAME=MODEL_ID=ARCHIVE_URI ...] [--fb-per-adapter 4] [--save-adapter NAME] [--concurrent]

Run it on the MOMO host from the v7nw package, with that model's trainer up (TUNIX_SAMPLER_PUBLISH=export,
TUNIX_MAX_RESIDENT_MODELS=3) and NO MOMO run on it. Everything trainer-side goes through the production code
(backends.AdapterTrainExpander: import_checkpoint, the training client from the state WITH optimizer, the tvg
prepare path, forward_backward, optim_step, save + export, PEFT download); the spec supplies what MOMO would use
(client env + train_client_env overlay, estimator, learning rate, train_max_seq, the three adapters and their
import records). `--import` overrides the spec's import record of an adapter (spec placeholders are refused).

Groups: the pickled TrainGroups MOMO-train persists (<out_dir>/train/<model>[/<adapter>]/stream/v*/ *.pkl), searched
recursively under --groups. Real AHC ones exist for b1 gemma and muse from the v6 runs:
  rq4-local/tvg/momo/results/ahc-b1-mtrain5{,-ext144}/out/*/train/<model>/stream/v*/      (on della: copy them over)
(a v7-gen out dir holds no trajectories, only jobs.jsonl and the pool: it cannot supply groups). The groups were
sampled by another adapter: this is a memory and timing gate, the gradient itself means nothing. Each fb uses a
different group while there are enough.

Steps: import x3 -> training client x3 (one after the other: HBM after each load is in the trainer log) ->
--fb-per-adapter forward_backwards per adapter, the adapters interleaved (with --concurrent the three adapters'
fbs overlap, as in a run) -> on ONE adapter: optim_step, save + export, PEFT download -> the three models are
unloaded again (the canary's own training models; the imported step-12 states are never written).

Prints a JSON summary (also <out>/summary.json): per adapter import / create seconds and every fb's seconds, datums
and tokens; optim, save + export and PEFT download seconds and bytes; and the per-chip HBM peak if the trainer serves
it. The 630ec918 trainer has no memory endpoint. It logs per chip `HBM[create_model/done] in_use=..G peak=..G
limit=..G` after every model load (and `HBM[<step>/oom1]` when a program load ran out of memory and was retried), and
every forward_backward log line carries `hbm=..G/peak=..G`. So read it on the trainer host while / after this runs:
    grep -hE 'HBM\\[|hbm=' <trainer run dir>/logs/* | tail -80
Pass: peak under the chip limit after the third create_model and through fb / optim / save, and no `/oom` tag.
Exit code 1 on any failure.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time

import httpx

HBM_HINT = ("the trainer serves no memory endpoint; on the trainer host: grep -hE 'HBM\\[|hbm=' <trainer run dir>/logs/* "
            "| tail -80  ('HBM[create_model/done] in_use=..G peak=..G limit=..G' after each of the 3 loads, 'hbm=..G/"
            "peak=..G' on every forward_backward line; pass = peak under the limit throughout and no 'HBM[.../oom' tag)")
HBM_PATHS = ('/api/v1/metrics', '/api/v1/memory', '/api/v1/hbm', '/metrics')


class _NoPublish:
    """The canary never serves an adapter: nothing may reach an ingress."""
    async def publish(self, exp, tar_path, digest=None):
        raise RuntimeError('canary: publish is not part of this gate')

    def sampling_client(self, exp, lora_name):
        raise RuntimeError('canary: no sampling')

    def session(self, exp):
        raise RuntimeError('canary: no ingress session')


def find_groups(roots: list[str]) -> list[str]:
    found = []
    for root in roots:
        if os.path.isfile(root):
            found.append(root)
            continue
        for d, _, files in os.walk(root):
            found += [os.path.join(d, f) for f in files if f.endswith('.pkl')]
    return sorted(found)


def build_units(args):
    """The model's three AdapterTrainExpanders exactly as cli.build makes them, minus serving."""
    from tpu.momo import cli
    from tpu.momo.backends import AdapterTrainExpander, TrainSettings
    spec = cli.load_spec(args.spec, runtime_files=False)
    m = args.model
    mc = spec['models'].get(m)
    if mc is None or mc['kind'] != 'farm_train' or not cli.v7_train(spec):
        raise SystemExit(f'{args.spec}: {m!r} is not a farm_train model of a train.mode v7 spec')
    envs = cli.load_client_envs(spec)
    penv, _, warnings = cli.process_environment(spec, envs)
    cli.apply_process_environment(penv)                 # the estimator switches prepare_minibatch reads
    env = envs[m]
    ms = cli.model_spec_from_env(env, m, mc.get('overrides'), log_path=os.path.join(args.out, 'rollouts'))
    fields = {k: mc[k] for k in cli.TRAIN_SETTING_KEYS if k in mc}
    fields.pop('ingress_url', None)
    fields.setdefault('adv_estimator', env['TTD_ADV_ESTIMATOR'])
    fields.update(trainer_url=args.trainer_url.rstrip('/'), backup_db='')     # (no DB-writeback wait in a canary)
    overrides = {}
    for item in args.imports:
        name, model_id, uri = item.split('=', 2)
        model_id, _, checkpoint = model_id.partition(':')
        overrides[name] = dict(model_id=model_id, checkpoint_id=checkpoint or f"{int(mc.get('start_step', 12)):06d}",
                               archive_uri=uri)
    mine = [a for a in spec['adapters'] if a['model'] == m]
    unknown = set(overrides) - {a['name'] for a in mine}
    if unknown:
        raise SystemExit(f'--import names {sorted(unknown)} are not adapters of {m} in the spec')
    lock, units = asyncio.Lock(), []
    for a in mine:
        source = dict(a.get('import') or {}, **overrides.get(a['name'], {}))
        bad = [k for k, v in source.items() if isinstance(v, str) and ('PLACEHOLDER' in v or 'TBD' in v)]
        if not source or bad:
            raise SystemExit(f"{a['name']}: no usable import record ({bad or 'missing'}): give --import "
                             f"{a['name']}=MODEL_ID=ARCHIVE_URI")
        settings = TrainSettings(**fields, state_path='', log_path=os.path.join(args.out, 'train', m, a['name']))
        units.append(AdapterTrainExpander(ms, settings, a['name'], ingress_url='http://canary.invalid',
                                          tar_path=a['tar'], trainer_lock=lock, source=source,
                                          base_model=mc.get('import_base_model'), publisher=_NoPublish()))
    return units, dict(model=m, model_name=ms.model_name, learning_rate=fields['learning_rate'],
                       train_max_seq=fields.get('train_max_seq'), adv_estimator=fields['adv_estimator'],
                       start_step=int(mc.get('start_step', 12)), env_warnings=warnings)


async def read_hbm(trainer_url: str) -> dict:
    async with httpx.AsyncClient(timeout=15.0) as http:
        for path in HBM_PATHS:
            try:
                r = await http.get(trainer_url.rstrip('/') + path)
                if r.status_code == 200:
                    return dict(source=path, data=r.json())
            except (httpx.HTTPError, ValueError):
                continue
    return dict(source=None, how_to_read=HBM_HINT)


async def run(args, units=None, info=None) -> dict:
    from tpu.momo.backends import _load_pickle
    if units is None:
        units, info = build_units(args)
    out = dict(info or {}, trainer=args.trainer_url, adapters={}, errors=[])
    files = find_groups(args.groups)
    out['groups_found'] = len(files)
    need = args.fb_per_adapter * len(units)
    if not files:
        out['errors'].append(f'no *.pkl stream group under {args.groups}')
        return out
    t_all = time.monotonic()
    opened = []
    try:
        # 1. import + training client, one adapter after the other (the trainer logs HBM after each load)
        for u in units:
            rec = out['adapters'][u.adapter_name] = dict(source=u.source, fb=[])
            t0 = time.monotonic()
            u.state_path = await u._import_state()
            rec['import_seconds'], rec['state_path'] = round(time.monotonic() - t0, 1), u.state_path
            t0 = time.monotonic()
            u.service, u.training = await u._open_training_client(u.state_path)
            rec['create_seconds'] = round(time.monotonic() - t0, 1)
            rec['model_id'] = getattr(u.training, 'model_id', None)
            opened.append(u)
        out['hbm_after_load'] = await read_hbm(args.trainer_url)

        # 2. forward_backward on real groups; the adapters interleave (round-robin, or overlapping with --concurrent)
        cursor = {'i': 0}

        async def one_fb(u):
            rec = out['adapters'][u.adapter_name]
            while True:                                  # next group that yields datums
                if cursor['i'] >= max(len(files), need) * 2:
                    raise RuntimeError('ran out of groups with trainable datums')
                path = files[cursor['i'] % len(files)]
                cursor['i'] += 1
                tg = await asyncio.to_thread(_load_pickle, path)
                t0 = time.monotonic()
                data, metrics = await u._prepare(tg)
                prep = time.monotonic() - t0
                if data:
                    break
            t0 = time.monotonic()
            fut = await u._enqueue_fb(data)
            await u._consume_fb(fut)
            rec['fb'].append(dict(group=os.path.basename(path), seconds=round(time.monotonic() - t0, 1),
                                  prepare_seconds=round(prep, 1), datums=len(data),
                                  dropped_too_long=int(metrics.get('train/dropped_too_long', 0) or 0)))

        async def adapter_fbs(u):
            for _ in range(args.fb_per_adapter):
                await one_fb(u)
        if args.concurrent:
            await asyncio.gather(*(adapter_fbs(u) for u in units))
        else:
            for _ in range(args.fb_per_adapter):
                for u in units:
                    await one_fb(u)
        for u in units:
            rec = out['adapters'][u.adapter_name]
            secs = [f['seconds'] for f in rec['fb']]
            rec['fb_seconds_mean'], rec['fb_seconds_max'] = round(sum(secs) / len(secs), 1), max(secs)
        out['hbm_after_fb'] = await read_hbm(args.trainer_url)

        # 3. one adapter: optim_step, save + export, PEFT download
        u = next((x for x in units if x.adapter_name == args.save_adapter), units[0])
        rec = out['adapters'][u.adapter_name]
        t0 = time.monotonic()
        await u._optim([])
        rec['optim_seconds'] = round(time.monotonic() - t0, 1)
        step = int(u.settings.start_step) + 1
        t0 = time.monotonic()
        ckpt = dict(await u._save_state(step))
        rec['save_export_seconds'] = round(time.monotonic() - t0, 1)
        rec['checkpoint'] = {k: ckpt.get(k) for k in ('state_path', 'sampler_path')}
        if not ckpt.get('state_path') or not ckpt.get('sampler_path'):
            raise RuntimeError(f'{u.adapter_name}: the save returned no state / sampler path: {ckpt}')
        dest = os.path.join(args.out, 'peft', f'{u.adapter_name}-step{step}.tar')
        t0 = time.monotonic()
        sha = await u._fetch_peft(ckpt['sampler_path'], dest)
        rec['peft_download_seconds'] = round(time.monotonic() - t0, 1)
        rec['peft_sha256'], rec['peft_bytes'], rec['peft_tar'] = sha, os.path.getsize(dest), dest
        out['saved_adapter'] = u.adapter_name
        out['hbm_after_save'] = await read_hbm(args.trainer_url)
    except Exception as exc:  # noqa: BLE001  (a gate: every failure is a result)
        out['errors'].append(f'{type(exc).__name__}: {exc}')
    finally:
        if not args.keep_loaded:
            for u in opened:                             # leave the trainer empty for the real run
                mid = getattr(u.training, 'model_id', None)
                if isinstance(mid, str) and mid:
                    await u._unload_model(mid)
            out['unloaded'] = True
    out['seconds'] = round(time.monotonic() - t_all, 1)
    if out['groups_found'] < need:
        out['note'] = f"{out['groups_found']} groups for {need} fbs: groups were reused"
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--spec', required=True, help='the v7nw TRAIN spec of the block (placeholders may be unfilled)')
    p.add_argument('--model', required=True, help="the trainer's model tag in the spec (gemma | muse)")
    p.add_argument('--trainer-url', required=True)
    p.add_argument('--import', dest='imports', action='append', default=[], metavar='NAME=MODEL_ID[:CKPT]=ARCHIVE_URI',
                   help="an adapter's step-12 state (overrides the spec's import record); up to three times")
    p.add_argument('--groups', action='append', required=True, help='directory (searched recursively) or .pkl file')
    p.add_argument('--fb-per-adapter', type=int, default=4)
    p.add_argument('--save-adapter', help='the adapter that takes the optim step + save (default: the first)')
    p.add_argument('--concurrent', action='store_true', help="overlap the three adapters' forward_backwards")
    p.add_argument('--keep-loaded', action='store_true', help='do not unload the three training models at the end')
    p.add_argument('--out', required=True, help='work directory (logs, the downloaded PEFT tar, summary.json)')
    args = p.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    summary = asyncio.run(run(args))
    n = [len(a.get('fb', [])) for a in summary.get('adapters', {}).values()]
    summary['passed'] = (not summary['errors'] and len(n) == 3 and all(x == args.fb_per_adapter for x in n)
                         and 'saved_adapter' in summary)
    if 'how_to_read' in (summary.get('hbm_after_save') or summary.get('hbm_after_load') or {}):
        summary['hbm'] = HBM_HINT
    text = json.dumps(summary, indent=1, sort_keys=True, default=str)
    print(text)
    with open(os.path.join(args.out, 'summary.json'), 'w') as f:
        f.write(text + '\n')
    return 0 if summary['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
