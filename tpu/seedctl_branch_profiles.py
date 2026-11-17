#!/usr/bin/env python3
"""Trainer + farm profiles of a run branched by tpu/seedctl_branch.py (prints by default; --write writes them).

Built from the SOURCE seed's own profiles (tpu/swarm/ray_train/profiles/rebut-seedctl-erdos-qwen-s<S>{,-farm}.json),
changing only:
  * run identity: run_id, root, SKYRL_RUN_ID, TTD_SICK_MARKER, unused compile-cache prefixes;
  * NUM_EPOCHS (the loop stops after that many steps) and resume_min_checkpoint_step = the branch batch K;
  * discovery group rebut-seedctl-<suffix> (its own farm; pool label seedctl-<suffix>);
  * hardware: --hw names the v5p-16 (tpu/seedctl_profiles.HOSTS): trainer on its host 0, farm on its host 1;
  * clone only: --label L = the target slot's seed (clone-top), as TTD_M0_LORA_SEED (a label: a resumed run never
    initialises a LoRA) and as the farm's inference.seed, so the engines start with --seed L*1000+slot+1 and copies of
    one source don't share sampling streams. continue keeps the source's label and engine seed.
Also prints the private-hosts.json rows to add on the discovery host (from the --hw seed's rows, renamed).

    python tpu/seedctl_branch_profiles.py --mode clone --source 4 --batch 5 \
        --dest rebut-seedctl-erdos-qwen-clonetop-s7 --epochs 10 --label 7 --hw 5nmb [--write]
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tpu import seedctl_profiles as sp  # noqa: E402
from tpu.seedctl_branch import DEST_RE, SEEDS  # noqa: E402

PROFILES = sp.P
PRIVATE_HOSTS = Path("/scratch/gpfs/ZHUANGL/sk7524/rq4-local/rebut/private-hosts.json")  # read only
HW = {name: (h0, h1, node) for name, h0, h1, node in sp.HOSTS.values()}
SOURCE_SEEDS = range(1, 11)  # engine seeds 1-10 are taken by the seed runs


def suffix(dest: str) -> str:
    return dest.removeprefix("rebut-seedctl-erdos-qwen-")


def load(name: str) -> dict:
    return json.loads((PROFILES / f"{name}.json").read_text())


def base(source: int):
    """The source seed's v5p-16 trainer + farm settings from the generator (tpu/seedctl_profiles). The profile FILES of
    seeds 3-9 now describe their v5p-32 / v5p-128 jobs (moved 2026-11-16), so branches must not copy them; the RL and
    client settings are the same in every layout."""
    return copy.deepcopy(sp.trainer(source)), copy.deepcopy(sp.farm(source))


def profiles(mode: str, source: int, batch: int, dest: str, epochs: int, hw: str, label: int | None = None):
    if mode not in ("continue", "clone") or source not in SEEDS or not DEST_RE.fullmatch(dest):
        raise ValueError(f"bad branch {mode} s{source} -> {dest}")
    if epochs <= batch:
        raise ValueError(f"NUM_EPOCHS {epochs} must exceed the branch batch {batch}")
    if (mode == "clone") != (label is not None):
        raise ValueError("--label is required for clone and not allowed for continue")
    # clone-top (user 2026-11-17): the label is the TARGET slot's seed (a seed run number other than the source), so the
    # copy samples with that slot's engine seeds; labels outside 1-10 remain allowed for extra copies.
    if label is not None and (label == source or not 0 < label < 2 ** 20):
        raise ValueError(f"clone label {label} must be the target slot's seed (not the source {source}) or a free label")
    h0, h1, node = HW[hw]
    src = sp.run_id(source)
    t, f = base(source)
    farm_id, group = dest + "-farm", f"rebut-seedctl-{suffix(dest)}"
    t.update(run_id=dest, root=f"~/.cache/{dest}", resume_min_checkpoint_step=batch, assigned_host_ips=[h0],
             physical_node=node)
    t["cache"]["inference_compile"] = f"{sp.B}/rebut/{dest}/unused-inference-compile"
    t["inference"]["external_pool_discovery_group"] = group
    env = t["client_env"]
    env.update(SKYRL_RUN_ID=dest, NUM_EPOCHS=str(epochs),
               TTD_SICK_MARKER=f"/home/gcpuser/.cache/{dest}/runs/{dest}/ENGINE-SICK")
    f.update(run_id=farm_id, root=f"~/.cache/{farm_id}", assigned_host_ips=[h1], physical_node=node)
    f["cache"]["trainer_compile"] = f"{sp.B}/rebut/{farm_id}/unused-trainer-compile"
    if label is not None:
        env["TTD_M0_LORA_SEED"] = str(label)
        f["inference"]["seed"] = label
    return t, f


def check(mode: str, source: int, batch: int, t: dict, f: dict):
    """Config validation + 'same as the source except the branch keys'."""
    from tpu.swarm.ray_train.config import Config
    for p in (t, f):
        Config.from_dict(copy.deepcopy(p)).validate()
    src = sp.run_id(source)
    st, sf = base(source)
    t_keys = {"run_id", "root", "resume_min_checkpoint_step", "assigned_host_ips", "physical_node"}
    env_keys = {"SKYRL_RUN_ID", "NUM_EPOCHS", "TTD_SICK_MARKER"} | ({"TTD_M0_LORA_SEED"} if mode == "clone" else set())
    bad = [k for k in set(t) | set(st)
           if k not in t_keys | {"cache", "inference", "client_env"} and t.get(k) != st.get(k)]
    bad += [f"cache.{k}" for k in set(t["cache"]) | set(st["cache"])
            if k != "inference_compile" and t["cache"].get(k) != st["cache"].get(k)]
    bad += [f"inference.{k}" for k in set(t["inference"]) | set(st["inference"])
            if k != "external_pool_discovery_group" and t["inference"].get(k) != st["inference"].get(k)]
    bad += [f"client_env.{k}" for k in set(t["client_env"]) | set(st["client_env"])
            if k not in env_keys and t["client_env"].get(k) != st["client_env"].get(k)]
    f_keys = {"run_id", "root", "assigned_host_ips", "physical_node"}
    bad += [f"farm.{k}" for k in set(f) | set(sf) if k not in f_keys | {"cache", "inference"} and f.get(k) != sf.get(k)]
    bad += [f"farm.cache.{k}" for k in set(f["cache"]) | set(sf["cache"])
            if k != "trainer_compile" and f["cache"].get(k) != sf["cache"].get(k)]
    bad += [f"farm.inference.{k}" for k in set(f["inference"]) | set(sf["inference"])
            if not (k == "seed" and mode == "clone") and f["inference"].get(k) != sf["inference"].get(k)]
    if bad:
        raise ValueError(f"unexpected differences from {src}: {sorted(bad)}")
    if t["resume_min_checkpoint_step"] != batch or int(t["client_env"]["NUM_EPOCHS"]) <= batch:
        raise ValueError("resume/epochs")


def discovery_rows(hw: str, dest: str, label_model="Qwen/Qwen3.5-27B"):
    """private-hosts.json rows for the new trainer/farm, copied from a seed run on the same v5p-16 and renamed."""
    seed = next(s for s, v in sp.HOSTS.items() if v[0] == hw)
    pool, group = f"seedctl-{suffix(dest)}", f"rebut-seedctl-{suffix(dest)}"
    try:
        doc = json.loads(PRIVATE_HOSTS.read_text())
        trainer = next(r for r in doc["trainers"] if r.get("run_id") == sp.run_id(seed))
        farm = next(r for r in doc["farms"] if r.get("name") == sp.farm_id(seed))
    except (OSError, StopIteration, KeyError, ValueError):
        trainer, farm = dict(model=label_model, external_ip="<h0 external ip>"), dict(external_ip="<h1 external ip>")
    trainer = dict(trainer, run_id=dest, group=group, farm_pools=[pool])
    farm = dict(farm, name=dest + "-farm", pool=pool)
    return trainer, farm


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("continue", "clone"), required=True)
    ap.add_argument("--source", type=int, required=True, choices=SEEDS)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--epochs", type=int, required=True, help="NUM_EPOCHS: the run stops after this many steps")
    ap.add_argument("--hw", required=True, choices=sorted(HW), help="v5p-16: trainer on host 0, farm on host 1")
    ap.add_argument("--label", type=int, help="clone: LoRA-seed label and farm engine seed")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--force", action="store_true", help="overwrite existing profiles")
    x = ap.parse_args(argv)
    t, f = profiles(x.mode, x.source, x.batch, x.dest, x.epochs, x.hw, x.label)
    check(x.mode, x.source, x.batch, t, f)
    print(f"== {x.dest}: {x.mode} of {sp.run_id(x.source)} at batch {x.batch}, NUM_EPOCHS {x.epochs} "
          f"({x.epochs - x.batch} new steps); trainer {t['assigned_host_ips']} farm {f['assigned_host_ips']} "
          f"({t['physical_node']}); group {t['inference']['external_pool_discovery_group']}; LoRA label "
          f"{t['client_env']['TTD_M0_LORA_SEED']}, engine seed {f['inference']['seed']}")
    tr, fr = discovery_rows(x.hw, x.dest)
    print("  private-hosts.json rows to add (discovery host; not written here):")
    print("    trainers +=", json.dumps(tr))
    print("    farms    +=", json.dumps(fr))
    for p in (t, f):
        path = PROFILES / f"{p['run_id']}.json"
        if not x.write:
            print(f"  would write {path}")
            continue
        if path.exists() and not x.force and json.loads(path.read_text()) != p:
            print(f"refusing to overwrite {path} (pass --force)", file=sys.stderr)
            return 2
        path.write_text(json.dumps(p, indent=2) + "\n")
        print(f"  wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
