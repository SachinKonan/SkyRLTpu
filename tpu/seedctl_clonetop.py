#!/usr/bin/env python3
"""Clone-top (user 2026-11-17): copy a top-3 pool member's step-K adapter and tree into a new run in us-central1.

Pool (user 2026-11-17): the Sept lottery run (stageC-pwc-n, unspliced), old 28k seeds 2-3 (rl28k-qwen35-erdos-s1-od-r4,
-s2-od16-r4) and the seed-controlled seeds 1-6. Any member may be a leader. A clone gets the leader's LoRA weights and
its step-K tree with PUCT visit counts reset (puct_n {}, puct_T 0; states, values, puct_m kept), a FRESH optimizer (the
archive has no optimizer_state.npz) and runs with the target slot's seed (profiles: tpu/seedctl_v5p128_profiles.py).

Adapters are rebuilt, not byte-copied, because the sources differ in packaging:
  * old seeds trained on v4 with logical_kv_heads 8: key/value kernel_lora_b hold each of the 4 KV heads twice
    (repeat-interleaved, head_dim 256; the pairs are bit-identical, checked here). They are collapsed to 4 heads.
  * the lottery run's meta carries September sharding specs; every clone gets the reference run's meta instead.
Every clone archive = the leader's (collapsed) lora_weights.npz + the reference meta, with tensor names, shapes and
dtypes checked against the reference archive. The run is registered under the reference run's model/checkpoint ids
(minimal registry from its trainer DB): only the adapter bytes and the tree carry the leader's state; model config
(base model, LoRA rank/alpha/targets) is the same for every pool member and is checked.

    python tpu/seedctl_clonetop.py --source old2 --batch 5 --dest rebut-seedctl-erdos-qwen-clonetop-s4 [--prepare|--go]

Clone-top-keep-target (user 2026-11-18): the TARGET seed keeps its own step-K adapter (and its own Adam where the
packaging allows) and its own engine seed, but takes the LEADER's step-K tree with the PUCT visit counts KEPT:
    --source <target> --tree-source <leader> --keep-visits --optimizer source   (new seeds: training archive copied
        byte for byte with its Adam, registry = the target's own model/checkpoint; as seedctl_branch 'continue')
    --source <old2|old3> --tree-source <leader> --keep-visits                   (old seeds: KV-collapsed LoRA, fresh
        Adam -- their v4 Adam moments have the 8-KV-head layout and are not collapsed)
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sqlite3
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tpu.merge_seeds_setup import Plan, describe, gs, ledger_row, tree_best  # noqa: E402
from tpu.seedctl_branch import DEST_RE, reset_visits, tree_name  # noqa: E402

E5, C1, C2 = 'gs://sk7524-tinker-tpu-us-east5', 'gs://sk7524-tinker-tpu-us-central1', 'gs://sk7524-tinker-tpu-us-central2'
DEST_BUCKET = C1
STAGE = Path('/scratch/gpfs/ZHUANGL/sk7524/rq4-local/rebut/seedctl_clonetop_stage')
MEMBER = 'qwen'


def _ray(bucket, run):
    return dict(bucket=bucket, run=run, logs=f'{bucket}/ray-training/{run}/client/tinker_log/{run}',
                ckpts=f'{bucket}/ray-training/{run}/checkpoints', db=f'{bucket}/ray-training/{run}/tinker-backup.db')


# Where each pool member's state lives (where its newest steps were written).
SOURCES = {
    'new1': _ray(E5, 'rebut-seedctl-erdos-qwen-s1-v2'), 'new2': _ray(E5, 'rebut-seedctl-erdos-qwen-s2-v2'),
    'new3': _ray(C1, 'rebut-seedctl-erdos-qwen-s3-v2'), 'new4': _ray(C1, 'rebut-seedctl-erdos-qwen-s4'),
    'new5': _ray(C1, 'rebut-seedctl-erdos-qwen-s5'), 'new6': _ray(C1, 'rebut-seedctl-erdos-qwen-s6'),
    'old2': dict(_ray(C2, 'rl28k-qwen35-erdos-s1-od-r4'), kv_dedup=True),
    'old3': dict(_ray(C2, 'rl28k-qwen35-erdos-s2-od16-r4'), kv_dedup=True),
    'lottery': dict(bucket=E5, run='stageC-pwc-n', logs=f'{E5}/skyrl-runs/stageC-pwc-n/tinker_log/stageC-pwc-n',
                    ckpts=f'{E5}/skyrl-checkpoints', db=None),
}
# Registry + meta reference: a seed-controlled run whose trainer DB and step-K archives are in GCS.
REF = 'new2'


def stem(name: str) -> str:
    return name.split("['attention']['attention']")[-1] if "['attention']" in name else name


def kv_dedup(arrays: dict, ref_shapes: dict) -> tuple[dict, list]:
    """Collapse repeat-interleaved KV heads in key/value kernel_lora_b to the reference head count (exact pairs only)."""
    out, notes = dict(arrays), []
    for k, a in arrays.items():
        want = ref_shapes.get(k)
        if want is None or tuple(a.shape) == tuple(want):
            continue
        if not ("kernel_lora_b" in k and ("['key']" in k or "['value']" in k)) or a.shape[:-1] != tuple(want[:-1]):
            raise SystemExit(f'{k}: shape {a.shape} vs reference {want}: not a KV-head repeat')
        factor, rem = divmod(a.shape[-1], want[-1])
        hd = 256  # Qwen3.5 full-attention head_dim
        if rem or factor != 2 or a.shape[-1] % hd or want[-1] % hd:
            raise SystemExit(f'{k}: {a.shape} -> {want}: unsupported KV repeat')
        h = a.reshape(*a.shape[:-1], a.shape[-1] // hd, hd)
        if not np.array_equal(h[..., 0::2, :], h[..., 1::2, :]):
            raise SystemExit(f'{k}: repeated KV heads are not identical; refusing to collapse')
        out[k] = np.ascontiguousarray(h[..., 0::2, :].reshape(want))
        notes.append(f'{stem(k)} {tuple(a.shape)} -> {tuple(want)} (pairs identical)')
    return out, notes


def read_archive(path: Path) -> tuple[dict, dict]:
    with tarfile.open(path) as tf:
        m = {x.name.split('/')[-1]: x for x in tf.getmembers() if x.isfile()}
        z = np.load(io.BytesIO(tf.extractfile(m['lora_weights.npz']).read()))
        meta = json.loads(tf.extractfile(m['tunix_checkpoint_meta.json']).read())
        return {k: z[k] for k in z.files}, meta


def write_archive(path: Path, arrays: dict, meta: dict):
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    data = buf.getvalue()
    meta_b = json.dumps(meta).encode()
    with tarfile.open(path, 'w:gz', compresslevel=1) as tf:
        for name, payload in (('lora_weights.npz', data), ('tunix_checkpoint_meta.json', meta_b)):
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            info.mtime = int(time.time())
            tf.addfile(info, io.BytesIO(payload))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--source', required=True, choices=sorted(SOURCES))
    ap.add_argument('--batch', type=int, default=5)
    ap.add_argument('--dest', required=True)
    ap.add_argument('--dest-bucket', default=DEST_BUCKET)
    ap.add_argument('--stage', default=str(STAGE))
    ap.add_argument('--tree-source', choices=sorted(SOURCES), help='take the step-K tree from this member (default --source)')
    ap.add_argument('--keep-visits', action='store_true', help="keep the tree's PUCT visit counts (default: reset)")
    ap.add_argument('--optimizer', choices=('fresh', 'source'), default='fresh',
                    help="source: copy --source's training archive (LoRA + Adam) and registry as is")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--prepare', action='store_true', help='reads, builds and checks locally; print the writes')
    mode.add_argument('--go', action='store_true', help='also perform the GCS writes (create-only)')
    x = ap.parse_args(argv)
    plan = Plan('go' if x.go else 'prepare' if x.prepare else 'dry')
    if not DEST_RE.fullmatch(x.dest) or 'clonetop' not in x.dest:
        raise SystemExit(f'bad dest {x.dest!r}')
    K = x.batch
    src, ref = SOURCES[x.source], SOURCES[REF]
    tsrc_name = x.tree_source or x.source
    tsrc = SOURCES[tsrc_name]
    keep_opt = x.optimizer == 'source'
    if keep_opt and (src.get('kv_dedup') or not src.get('db')):
        raise SystemExit(f'--optimizer source needs a seed-controlled member (same packaging + trainer DB), not {x.source}')
    mode_name = 'clone-top-keep-target' if tsrc_name != x.source else 'clone-top'
    ref_name = x.source if keep_opt else REF
    if keep_opt:  # the target's own registry / model and checkpoint ids
        ref = src
    d = Path(x.stage) / f'{x.dest}'
    if plan.mode != 'dry':
        d.mkdir(parents=True, exist_ok=True)
    dest_uri = f'{x.dest_bucket}/ray-training/{x.dest}'
    print(f'# {mode_name}: weights {x.source}@{K} (optimizer {x.optimizer}), tree {tsrc_name}@{K} '
          f'(visits {"kept" if x.keep_visits else "reset"}) -> {dest_uri} ({plan.mode})')

    def refuse():
        import subprocess
        if subprocess.run(gs('ls', f'{dest_uri}/'), capture_output=True).returncode == 0:
            raise SystemExit(f'{dest_uri} exists; refusing')
    plan.check(refuse, f'destination must not exist: {dest_uri}')

    # Source: ledger row K, tree K, sampler archive K (LoRA without Adam).
    plan.read(gs('cp', f"{src['logs']}/member_{MEMBER}/checkpoints.jsonl", d / 'src_ledger.jsonl'), f'{x.source}: ledger')
    plan.read(gs('cp', f"{tsrc['logs']}/{tree_name(K)}", d / 'src_tree.json'), f'{tsrc_name}: tree after {K} steps')
    info = {}

    def src_row():
        row = ledger_row(d / 'src_ledger.jsonl', K)
        if not row or not row.get('sampler_path'):
            raise SystemExit(f'{x.source}: no ledger row for batch {K}')
        model = row['state_path'].split('/')[2]
        info.update(src_model=model, src_ckpt=f'{K:06d}', src_row=row)
        tree = json.loads((d / 'src_tree.json').read_text())
        if tree.get('step') != K:
            raise SystemExit(f'{tsrc_name}: tree step {tree.get("step")} != {K}')
        info.update(src_best_c5=-tree_best(tree), src_states=len(tree['states']))
        print(f"  {x.source}: ledger {row['state_path']}; {tsrc_name} tree {K}: {len(tree['states'])} states, "
              f"best C5 {-tree_best(tree)!r}")
    plan.check(src_row, f'{x.source}: ledger row {K} + {tsrc_name} tree step {K}')
    src_archive = lambda: f"{src['ckpts']}/{info['src_model']}/sampler_weights/{K:06d}.tar.gz"  # noqa: E731
    if plan.mode != 'dry':
        plan.read(gs('cp', src_archive(), d / 'src_sampler.tar.gz'), f'{x.source}: sampler archive {K}')
        if keep_opt:
            plan.read(gs('cp', f"{src['ckpts']}/{info['src_model']}/{K:06d}.tar.gz", d / 'src_training.tar.gz'),
                      f'{x.source}: training archive {K} (LoRA + Adam)')

    # Reference: ledger row K, sampler archive K (meta + shapes), trainer DB (registry).
    plan.read(gs('cp', f"{ref['logs']}/member_{MEMBER}/checkpoints.jsonl", d / 'ref_ledger.jsonl'), f'{ref_name}: ledger')

    def ref_row():
        row = ledger_row(d / 'ref_ledger.jsonl', K)
        info.update(ref_model=row['state_path'].split('/')[2], ref_ckpt=f'{K:06d}')
        print(f"  reference {REF}: {row['state_path']}")
    plan.check(ref_row, f'{REF}: ledger row {K}')
    if plan.mode != 'dry':
        plan.read(gs('cp', f"{ref['ckpts']}/{info['ref_model']}/sampler_weights/{K:06d}.tar.gz", d / 'ref_sampler.tar.gz'),
                  f'{REF}: sampler archive {K} (meta + shapes)')
        if not (d / 'ref.db').exists():
            plan.read(gs('cp', ref['db'], d / 'ref.db'), f'{REF}: trainer registry DB')

    # Build the clone archive.
    archive = d / 'clone.tar.gz'

    def build_keep():
        with tarfile.open(d / 'src_training.tar.gz') as tf:
            names = {m.name.split('/')[-1] for m in tf.getmembers() if m.isfile()}
        if names != {'lora_weights.npz', 'optimizer_state.npz', 'tunix_checkpoint_meta.json'}:
            raise SystemExit(f'training archive members {sorted(names)}')
        t_arr, _ = read_archive(d / 'src_training.tar.gz')
        s_arr, _ = read_archive(d / 'src_sampler.tar.gz')
        if set(t_arr) != set(s_arr) or not all(np.array_equal(t_arr[k], s_arr[k]) for k in s_arr):
            raise SystemExit('training and sampler LoRA differ')
        import shutil
        shutil.copy(d / 'src_training.tar.gz', archive)
        info.update(transform=['none: training archive copied byte for byte (LoRA + Adam)'], lora_sha256=hashlib.sha256(
            b''.join(np.ascontiguousarray(s_arr[k]).tobytes() for k in sorted(s_arr))).hexdigest())
        print(f'  keep-target archive: {x.source} training archive {K} as is ({len(s_arr)} LoRA tensors + Adam)')

    def build():
        if keep_opt:
            return build_keep()
        s_arr, s_meta = read_archive(d / 'src_sampler.tar.gz')
        r_arr, r_meta = read_archive(d / 'ref_sampler.tar.gz')
        r_shapes = {k: v.shape for k, v in r_arr.items()}
        if set(s_arr) != set(r_arr):
            raise SystemExit(f'tensor names differ: {sorted(set(s_arr) ^ set(r_arr))[:4]}')
        notes = []
        if src.get('kv_dedup'):
            s_arr, notes = kv_dedup(s_arr, r_shapes)
        bad = [k for k in r_arr if s_arr[k].shape != r_arr[k].shape or s_arr[k].dtype != r_arr[k].dtype]
        if bad:
            raise SystemExit(f'shape/dtype mismatch after transform: {bad[:3]}')
        sc, rc = dict(s_meta.get('lora_config') or {}), dict(r_meta.get('lora_config') or {})
        sc.pop('seed', None), rc.pop('seed', None)
        if sc != rc:
            raise SystemExit(f'lora_config differs beyond the seed: {sc} vs {rc}')
        meta = {k: v for k, v in r_meta.items() if k != 'optimizer_layouts'}
        write_archive(archive, s_arr, meta)
        back, _ = read_archive(archive)
        assert all(np.array_equal(back[k], s_arr[k]) for k in s_arr)
        info.update(transform=notes or ['none (shapes match)'], lora_sha256=hashlib.sha256(
            b''.join(np.ascontiguousarray(back[k]).tobytes() for k in sorted(back))).hexdigest())
        print(f'  clone archive: {len(s_arr)} tensors from {x.source}, meta from {REF}; transform: {info["transform"]}')
    plan.check(build, 'clone archive = source LoRA (KV heads collapsed if needed) + reference meta; names/shapes/'
                      'dtypes == reference; lora_config equal except seed')

    # Registry (reference run's model/checkpoint ids), tree with visits reset, ledger, provenance.
    reg = d / 'tinker-backup.db'

    def registry():
        if reg.exists():
            reg.unlink()
        from tpu.science.circuit_weight_handoff import minimal_registry
        minimal_registry(d / 'ref.db', reg, info['ref_model'], info['ref_ckpt'])
        with sqlite3.connect(f'file:{reg}?mode=ro', uri=True) as con:
            rows = con.execute('SELECT model_id, checkpoint_id, checkpoint_type, status FROM checkpoints').fetchall()
        if rows != [(info['ref_model'], info['ref_ckpt'], 'TRAINING', 'COMPLETED')]:
            raise SystemExit(f'registry rows {rows}')
        print(f'  registry: {rows[0]}')
    plan.check(registry, f'minimal registry from {REF} (1 session, 1 model, checkpoint {K})')

    logs = d / 'client_log'

    def files():
        tree = json.loads((d / 'src_tree.json').read_text())
        if not x.keep_visits:
            tree = reset_visits(tree)
        (logs / f'member_{MEMBER}').mkdir(parents=True, exist_ok=True)
        (logs / tree_name(K)).write_text(json.dumps(tree))
        fresh = f'{K:06d}' if keep_opt else f'fresh-{K:06d}'
        row = dict(name=f'{K:06d}', batch=K, state_path=f"tinker://{info['ref_model']}/weights/{fresh}",
                   sampler_path=f"tinker://{info['ref_model']}/{info['ref_ckpt']}",
                   branch_source=info['src_row']['state_path'], branch_mode=mode_name)
        (logs / f'member_{MEMBER}' / 'checkpoints.jsonl').write_text(json.dumps(row) + '\n')
        (logs / 'global_step.json').write_text(json.dumps({'global_step': K}) + '\n')
        (logs / 'branch_setup.json').write_text(json.dumps(dict(
            mode=mode_name, tree_source=tsrc_name, tree_source_run=tsrc['run'], dest_run=x.dest, dest=dest_uri, batch=K, source=x.source, source_run=src['run'],
            source_bucket=src['bucket'], source_state=info['src_row']['state_path'], source_best_c5=info['src_best_c5'],
            reference=ref_name, registry=dict(model=info['ref_model'], checkpoint=info['ref_ckpt']),
            weights=dict(transform=info['transform'], lora_sha256=info['lora_sha256'],
                         optimizer=('source: the training archive carries its own optimizer_state.npz' if keep_opt
                                    else 'fresh: archive has no optimizer_state.npz')),
            tree=dict(rule=('as is (visits kept)' if x.keep_visits else 'puct_n {} and puct_T 0; states, values, puct_m kept'),
                      states=len(tree['states'])),
            time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())), indent=1) + '\n')
        info['fresh'] = fresh
        print(f'  tree {K}: {len(tree["states"])} states, visits {"kept" if x.keep_visits else "reset"}; '
              f'ledger -> {row["state_path"]}')
    plan.check(files, 'client log: tree, ledger row, global step, provenance')

    def writes():
        m, ck, fr = info['ref_model'], info['ref_ckpt'], info['fresh']
        plan.write(gs('cp', '--if-generation-match=0', archive, f'{dest_uri}/checkpoints/{m}/{fr}.tar.gz'),
                   'trainer archive (LoRA + Adam)' if keep_opt else 'trainer archive (LoRA only)')
        plan.write(gs('cp', '--if-generation-match=0', d / 'src_sampler.tar.gz' if keep_opt else archive,
                      f'{dest_uri}/checkpoints/{m}/sampler_weights/{ck}.tar.gz'), 'sampler archive')
        plan.write(gs('cp', '--if-generation-match=0', reg, f'{dest_uri}/tinker-backup.db'), 'registry')
        for rel in (f'member_{MEMBER}/checkpoints.jsonl', tree_name(K), 'global_step.json', 'branch_setup.json'):
            plan.write(gs('cp', '--if-generation-match=0', logs / rel, f'{dest_uri}/client/tinker_log/{x.dest}/{rel}'), f'client log {rel}')
    if plan.mode != 'dry':
        writes()
    else:
        print('[dry] prepare builds the archive/registry/tree locally; --go writes them create-only')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
