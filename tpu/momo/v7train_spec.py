"""Derive a MOMO v7-train block spec (template) from a v7-gen spec and the block's MOMO-train v6 spec.

    python -m tpu.momo.v7train_spec V7GEN.json MTRAIN.json [OTHER_MTRAIN.json ...] -o OUT.json [--update-groups 16]

From the v7-gen spec: everything (trees, the 9 adapters with their tars and ingresses, budget, selection, tree
schedule, capacity). From the block's v6 spec (MTRAIN.json), per TPU model: learning_rate, train_max_seq, start_step
and the other trainer settings, the train block's inflight_fb / drain_timeout_seconds, and the trained run's client env
as `train_client_env` (its estimator keys are laid over the ingress client env, cli.TRAIN_OVERLAY_KEYS). Every TPU
model becomes farm_train with ALL its adapters trainable on one trainer; Inkling gets a train_url.

What a v6 spec cannot give is marked 'TBD' (cli.load_spec refuses those until they are filled in):
  models.<m>.trainer_url / backup_db   the NEW multi-adapter trainer of the block (the v6 trainer's host is quoted)
  adapters[].import.archive_uri        each seed's step-12 training-state archive (and model_id where no v6 spec of
                                       any block trained that seed; every MTRAIN.json given is searched for it)
  models.inkling.train_url             the multi-adapter Inkling shim (or one train_url per adapter)
Not copied from the v6 spec: `health` (its per-job counts assume 8 parents of one model per job; a v7 job gives a
model about a third of that) and the selection / queue settings of the table rule.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys

TRAINER_KEYS = ('learning_rate', 'train_max_seq', 'start_step', 'loss_fn', 'adv_estimator', 'adv_estimator_beta',
                'kl_penalty_coef', 'lora_rank', 'writeback_timeout')


def seed_key(adapter_name: str) -> str:
    """'circuit-gemma-s1-a12' / 'circuit-gemma-s1-mtrain' / 'erdos-muse-s3-a12-mtrain' -> 'circuit-gemma-s1'."""
    parts = adapter_name.split('-')
    for i, p in enumerate(parts):
        if len(p) > 1 and p[0] == 's' and p[1:].isdigit():
            return '-'.join(parts[:i + 1])
    return adapter_name


def known_states(mtrain_specs: list[dict]) -> dict[str, dict]:
    """seed key -> {model_id, checkpoint_id, run}: the step-12 states the v6 specs resumed (state_path
    tinker://<model_id>/weights/<checkpoint_id>; run = the v6 trainer run that had it restored)."""
    out = {}
    for spec in mtrain_specs:
        for a in spec['adapters']:
            mc = spec['models'][a['model']]
            if mc.get('kind') != 'farm_train' or not str(mc.get('state_path', '')).startswith('tinker://'):
                continue
            model_id, _, checkpoint_id = mc['state_path'][len('tinker://'):].partition('/weights/')
            run = mc['backup_db'].rsplit('/', 2)[-2] if mc.get('backup_db') else None
            out.setdefault(seed_key(a['name']), dict(model_id=model_id, checkpoint_id=checkpoint_id, run=run,
                                                     bucket=mc['backup_db'].rsplit('/', 2)[0] if run else None))
    return out


def v7train_spec(gen: dict, mtrain: dict, others: list[dict] | None = None, *, update_groups: int = 16) -> dict:
    if gen['selection'].get('rule') != 'tree_adapter_ts' or 'train' in gen:
        raise ValueError('the first spec must be a v7-gen spec (selection.rule tree_adapter_ts, no train block)')
    if (mtrain.get('train') or {}).get('mode') != 'v6':
        raise ValueError('the second spec must be a MOMO-train v6 spec (train.mode v6)')
    states = known_states([mtrain] + list(others or []))
    s = copy.deepcopy(gen)
    for key in ('block', 'out_dir'):
        if key in s:
            s[key] = s[key].replace('v7gen', 'v7train') if 'v7gen' in s[key] else s[key] + '-v7train'
    tr = mtrain['train']
    s['train'] = {'mode': 'v7', 'update_groups': int(update_groups), 'inflight_fb': int(tr.get('inflight_fb', 2)),
                  **({'drain_timeout_seconds': tr['drain_timeout_seconds']} if 'drain_timeout_seconds' in tr else {}),
                  **({'update_timeout_seconds': tr['update_timeout_seconds']} if 'update_timeout_seconds' in tr
                     else {})}
    for m, mc in gen['models'].items():
        t = mtrain['models'].get(m)
        if t is None:
            raise ValueError(f'model {m} of the v7-gen spec is not in the v6 spec')
        if mc['kind'] == 'tinker':
            s['models'][m] = dict(mc, train_url='TBD: the multi-adapter Inkling training shim '
                                               '(SHIM_MULTIADAPTER_TRAIN_API.md); or one train_url per adapter')
            continue
        if t.get('kind') != 'farm_train':
            continue                       # frozen in the v6 spec: stays a frozen farm model
        new = {'kind': 'farm_train', 'slots': mc['slots'], 'client_env': mc['client_env']}
        if 'overrides' in mc:
            new['overrides'] = mc['overrides']
        new['train_client_env'] = t['client_env']
        new['trainer_url'] = f"TBD: the block's multi-adapter {m} trainer (v6 trainer: {t.get('trainer_url')})"
        new['backup_db'] = f"TBD: gs://.../ray-training/<new trainer run>/tinker-backup.db (v6: {t.get('backup_db')})"
        new.update({k: t[k] for k in TRAINER_KEYS if k in t})
        s['models'][m] = new
        step = int(t.get('start_step', 12))
        for a in s['adapters']:
            if a['model'] != m:
                continue
            st = states.get(seed_key(a['name']))
            if st:
                uri = (f"TBD: verify {st['bucket']}/{st['run']}/checkpoints/{st['model_id']}/{st['checkpoint_id']}"
                       '.tar.gz (or the seed run\'s own mirror)')
                a['import'] = {'model_id': st['model_id'], 'checkpoint_id': st['checkpoint_id'], 'archive_uri': uri}
            else:
                a['import'] = {'model_id': f"TBD: the model id of {seed_key(a['name'])}'s training run",
                               'checkpoint_id': f'{step:06d}',
                               'archive_uri': 'TBD: gs://.../ray-training/<seed run>/checkpoints/<model_id>/'
                                              f'{step:06d}.tar.gz'}
    return s


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('v7gen')
    p.add_argument('mtrain', nargs='+', help="the block's v6 spec first; further v6 specs only supply seed states")
    p.add_argument('-o', '--out', required=True)
    p.add_argument('--update-groups', type=int, default=16)
    args = p.parse_args(argv)
    load = lambda path: json.load(open(path))
    spec = v7train_spec(load(args.v7gen), load(args.mtrain[0]), [load(x) for x in args.mtrain[1:]],
                        update_groups=args.update_groups)
    with open(args.out, 'w') as f:
        json.dump(spec, f, indent=1)
        f.write('\n')
    todo = sum(1 for line in json.dumps(spec, indent=1).splitlines() if 'TBD' in line)
    print(f'{args.out}: {len(spec["adapters"])} adapters, trainable '
          f'{sorted(m for m, mc in spec["models"].items() if mc["kind"] == "farm_train" or mc.get("train_url"))}, '
          f'{todo} TBD fields')
    return 0


if __name__ == '__main__':
    sys.exit(main())
