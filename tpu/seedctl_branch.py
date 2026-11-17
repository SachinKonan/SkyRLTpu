#!/usr/bin/env python3
"""Seed-controlled Erdős runs: branch a seed run S at batch K under a new run id (dry run by default).

Sources are the v5p seed runs rebut-seedctl-erdos-qwen-s{1..9} (tpu/seedctl_profiles.py); K = batch = number of
completed steps (tree puct_sampler_step_K.json, ledger row batch K, metrics row K-1 has the same best).

  continue  the new run resumes S at batch K with S's exact state: trainer archive (LoRA + Adam) copied byte for
            byte under the same model/checkpoint id, S's step-K tree as is. Prune arm (top seeds go on from step 5).
            Extending a run (6x15, 3x30) needs no branch: relaunch the SAME run id with a larger NUM_EPOCHS (LR is
            constant; the ledger/tree/metrics/retention of the run stay intact; zero GCS writes).
  clone     the new run starts at batch K from S's LoRA with a FRESH optimizer and a copy of S's step-K tree whose
            visit counts are reset (puct_n {}, puct_T 0; states, values and puct_m kept). Clone-top arm: the copy runs with
            the target slot's seed (--label = that seed).

Fresh optimizer, from the code: the client resumes from the ledger row with
create_training_client_from_state_with_optimizer; the tinker SDK's `optimizer` flag is dropped by the server
(skyrl/tinker/api.py LoadWeightsRequest has no such field; engine.process_load_weights always calls
backend.load_checkpoint) and TunixBackend.load_checkpoint restores Adam whenever optimizer_state.npz is in the archive,
else leaves the new model slot's freshly initialised optimizer (count 0, zero moments). So "fresh" = a training
archive without optimizer_state.npz. (TTD_INIT_STATE_PATH_<TAG> would not help: same load path, and it only applies
with no ledger row, i.e. batch 0.) The source's own sampler archive sampler_weights/K.tar.gz is exactly that:
lora_weights.npz byte-identical to the training archive's and the same meta minus optimizer_layouts (checked on
rebut-seedctl-erdos-qwen-s2 batch 2). The clone's training archive is a server-side copy of it under the new id
fresh-K; --prepare re-proves the identity per source by streaming both archives.
FRESH ONLY ON A NEW TRAINER: load_checkpoint keeps a slot's existing Adam moments when the archive has none, so a
clone must start as its own run on a freshly started trainer (never reload fresh-K into a slot that has stepped).

Per destination (create-only writes, --if-generation-match=0; refuses if the destination run exists):
  checkpoints/<model>/<ckpt>.tar.gz           continue: S's training archive; clone: S's sampler archive (fresh-K)
  checkpoints/<model>/sampler_weights/K.tar.gz S's sampler archive (so the ledger row carries sampler_path and the
                                               checkpoint retention plan works; merge-style rows without it made
                                               checkpoint_plan fail every sync, so trainer disks were never reclaimed)
  tinker-backup.db                            minimal registry (tpu/science/circuit_weight_handoff.minimal_registry):
                                               S's session, model and TRAINING checkpoint K; the trainer's start-up
                                               reconcile registers the ledger row's checkpoints (archives present)
  client/tinker_log/<dest>/member_qwen/checkpoints.jsonl  one row: batch K -> state_path, sampler_path
  client/tinker_log/<dest>/puct_sampler_step_K.json       continue: S's file byte for byte; clone: counts reset
  client/tinker_log/<dest>/global_step.json               K
  client/tinker_log/<dest>/branch_setup.json              provenance
No metrics.jsonl / life_state.json (pre-branch series stay in S; provenance records S's step-K best).

    python tpu/seedctl_branch.py split --arm prune-bottom|clone-top [--batch 5] [--c5 SEED=C5 ...]
    python tpu/seedctl_branch.py continue --source 4 --batch 5 --dest rebut-seedctl-erdos-qwen-prune-s4 [--prepare|--go]
    python tpu/seedctl_branch.py clone --source 4 --batch 5 --dest rebut-seedctl-erdos-qwen-clonetop-s7 [--prepare|--go]
Profiles of the new runs: tpu/seedctl_branch_profiles.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sqlite3
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tpu.merge_seeds_setup import Plan as _Plan  # noqa: E402
from tpu.merge_seeds_setup import describe, gs, ledger_row, sha256, tree_best  # noqa: E402
from tpu.seedctl_profiles import run_id as seed_run  # noqa: E402

BUCKET = "gs://sk7524-tinker-tpu-us-east5"
MEMBER = "qwen"
SEEDS = tuple(range(1, 10))            # the v5p seed runs (seed 10 is hardware-mixed, labeled separately)
STAGE = Path("/scratch/gpfs/ZHUANGL/sk7524/rq4-local/rebut/seedctl_branch_stage")  # source DBs (~350 MB each)
TOP = 3
BETA_MAX = 1e6                         # one-bit entropic beta (Inkling grid, user 2026-11-16): see shares()
SEED_STEP_CAP = 30                     # prune-bottom: no seed runs past step 30 in total; overflow goes down the ranking
PRUNE_STEPS = 45                       # prune-bottom (was prune-base; user 2026-11-17): the other 45 model-steps split among the top 3
CLONE_SLOTS = 6                        # clone-top: the 6 non-top slots become copies of the top-3 adapters, 2 each
CLONE_STEPS = 5                        # every clone runs 5 more steps (K -> K+5)
DEST_RE = re.compile(r"rebut-seedctl-erdos-qwen-[a-z0-9][a-z0-9-]{0,40}")
TRAINING_MEMBERS = {"lora_weights.npz", "optimizer_state.npz", "tunix_checkpoint_meta.json"}
SAMPLER_MEMBERS = {"lora_weights.npz", "tunix_checkpoint_meta.json"}


# ---------------------------------------------------------------------------------------------------------------
# w split (REVIEW.md section 5)
# ---------------------------------------------------------------------------------------------------------------

def rank(c5: dict[int, float]) -> list[int]:
    """Seeds by best C5 at the cut, lower first; exact ties: lower seed number first (assumption, REVIEW is silent)."""
    return sorted(c5, key=lambda s: (c5[s], s))


def one_bit_beta(r: list[float], delta: float = math.log(2), beta_max: float = BETA_MAX, iters: int = 60) -> float:
    """Smallest beta with KL(softmax(beta*r) || Uniform) >= delta: the same bisection as
    ttt_discover.rl.train._solve_one_bit_beta (our entropic advantage), on plain floats. Near-ties that never reach
    delta return the last bracket bound (best effort, near-uniform shares); k < 2 returns 0."""
    k = len(r)
    if k < 2:
        return 0.0
    top_r, log_k = max(r), math.log(k)

    def kl_hat(beta: float) -> float:
        logits = [beta * (x - top_r) for x in r]
        m = max(logits)
        lse = m + math.log(sum(math.exp(v - m) for v in logits))
        return sum(math.exp(v - lse) * (v - lse + log_k) for v in logits)

    lo, hi = 0.0, 1.0
    if kl_hat(hi) < delta:
        while hi < beta_max and kl_hat(hi) < delta:
            hi *= 2.0
        if kl_hat(hi) < delta:
            return hi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if kl_hat(mid) < delta:
            lo = mid
        else:
            hi = mid
    return hi


def shares(c5: dict[int, float], top: int = TOP) -> dict[int, float]:
    """w = softmax(beta * -C5) over the `top` best seeds (ordered best first), beta = one-bit entropic beta:
    the smallest beta with KL(w || uniform over the top) = log 2 (Inkling grid rule, user 2026-11-16)."""
    keep = rank(c5)[:top]
    r = [-c5[s] for s in keep]
    beta = one_bit_beta(r)
    logits = [beta * (x - max(r)) for x in r]
    raw = [math.exp(v - max(logits)) for v in logits]
    return {s: x / sum(raw) for s, x in zip(keep, raw)}


def largest_remainder(w: dict[int, float], total: int) -> dict[int, int]:
    """Hamilton rounding of total * w: floors, then one more unit to the largest remainders.

    Equal remainders go to the larger share, then to the earlier entry of `w` (best C5 first) -- assumption,
    REVIEW is silent on ties. Sum is exactly `total`.
    """
    if total < 0 or not w:
        raise ValueError("need shares and a nonnegative total")
    quota = {s: total * x for s, x in w.items()}
    out = {s: math.floor(q) for s, q in quota.items()}
    order = list(w)
    by_remainder = sorted(w, key=lambda s: (-(quota[s] - out[s]), -w[s], order.index(s)))
    for s in by_remainder[:total - sum(out.values())]:
        out[s] += 1
    assert sum(out.values()) == total
    return out


def cap_down_ranking(n: dict[int, int], cap: int) -> dict[int, int]:
    """Clip each share at `cap`; pass each overflow to the next seeds down the ranking that still have room."""
    out, carry = {}, 0
    for s in n:  # n is ordered best first
        want = n[s] + carry
        out[s] = min(want, cap)
        carry = want - out[s]
    if carry:
        raise ValueError(f'{carry} units do not fit under a cap of {cap} per seed')
    return out


def allocate(c5: dict[int, float], total: int, top: int = TOP, cap: int | None = None) -> list[dict]:
    """Split `total` among the top seeds by w (largest remainder). cap = most units one seed may take (prune:
    SEED_STEP_CAP - fork step), overflow passed down the ranking."""
    w = shares(c5, top)
    n = largest_remainder(w, total)
    if cap is not None:
        n = cap_down_ranking(n, cap)
    best = min(c5.values())
    return [dict(seed=s, c5=c5[s], gap=c5[s] - best, w=w[s], n=n[s]) for s in w]


# ---------------------------------------------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------------------------------------------

def run_uri(run: str) -> str:
    return f"{BUCKET}/ray-training/{run}"


def logs_uri(run: str) -> str:
    return f"{run_uri(run)}/client/tinker_log/{run}"


def tree_name(batch: int) -> str:
    return f"puct_sampler_step_{batch:06d}.json"


def best_c5(tree: dict) -> float:
    """Best C5 in a tree (state value = -C5)."""
    return -tree_best(tree)


def metrics_best(path: Path, batch: int):
    """pool/best_value of the LAST metrics row of `batch` (a re-run step after a preemption appends a newer row)."""
    rows = {}
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row.get("progress/batch")] = row
    return rows.get(batch, {}).get("pool/best_value")


def parse_state_path(path: str) -> tuple[str, str]:
    m = re.fullmatch(r"tinker://([A-Za-z0-9_-]+)/weights/([A-Za-z0-9_-]+)", path or "")
    if not m:
        raise SystemExit(f"bad state_path {path!r}")
    return m.group(1), m.group(2)


def stage_source(plan: Plan, seed: int, batch: int, stage: Path) -> Path:
    """Read S's ledger, step-K tree and metrics; verify they agree. Leaves verified.json in the returned dir."""
    run = seed_run(seed)
    d = stage / "sources" / f"s{seed}-{batch:06d}"
    if plan.mode != "dry":
        d.mkdir(parents=True, exist_ok=True)
    logs = logs_uri(run)
    plan.read(gs("cp", f"{logs}/member_{MEMBER}/checkpoints.jsonl", d / "checkpoints.jsonl"), f"s{seed}: ledger")
    plan.read(gs("cp", f"{logs}/{tree_name(batch)}", d / "tree.json"), f"s{seed}: tree after {batch} steps")
    plan.read(gs("cp", f"{logs}/metrics.jsonl", d / "metrics.jsonl"), f"s{seed}: metrics")

    def verify():
        row = ledger_row(d / "checkpoints.jsonl", batch)
        if not row or not row.get("sampler_path"):
            raise SystemExit(f"s{seed}: no ledger row for batch {batch} with state_path and sampler_path: {row}")
        model, ckpt = parse_state_path(row["state_path"])
        if row["sampler_path"] != f"tinker://{model}/{ckpt}" or ckpt != f"{batch:06d}":
            raise SystemExit(f"s{seed}: unexpected ledger row {row}")
        tree = json.loads((d / "tree.json").read_text())
        if tree.get("step") != batch:
            raise SystemExit(f"s{seed}: tree step field {tree.get('step')} != {batch}")
        best = tree_best(tree)
        want = metrics_best(d / "metrics.jsonl", batch - 1)
        if want != best:
            raise SystemExit(f"s{seed}: tree {batch} best {best!r} != metrics batch {batch - 1} {want!r}")
        info = dict(seed=seed, run=run, batch=batch, model=model, ckpt=ckpt, ledger_row=row,
                    tree=f"{logs}/{tree_name(batch)}", tree_sha256=sha256(d / "tree.json"),
                    states=len(tree["states"]), initial=len(tree.get("initial_states") or []),
                    puct_T=tree.get("puct_T"), puct_n_entries=len(tree.get("puct_n") or {}),
                    best_value=best, best_c5=-best, metrics_row=batch - 1)
        (d / "verified.json").write_text(json.dumps(info, indent=1) + "\n")
        print(f"  s{seed}: ledger batch {batch} -> {row['state_path']} (+ sampler); tree {batch}: {info['states']} "
              f"states, T {info['puct_T']}, best C5 {-best!r} == metrics batch {batch - 1}")
    plan.check(verify, f"s{seed}: ledger row batch {batch} (state + sampler path), tree step field {batch}, tree best "
                       f"== metrics batch {batch - 1} pool/best_value")
    return d


# ---------------------------------------------------------------------------------------------------------------
# Archives
# ---------------------------------------------------------------------------------------------------------------

def stream_archive(uri: str) -> dict:
    """Members (name -> size), sha256 of lora_weights.npz and the parsed meta of a .tar.gz on GCS, streamed."""
    members, lora, meta = {}, None, None
    with subprocess.Popen(gs("cat", uri), stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|gz") as archive:
            for info in archive:
                if not info.isfile():
                    continue
                name = info.name.lstrip("/").removeprefix("./")
                members[name] = info.size
                stream = archive.extractfile(info)
                if name == "lora_weights.npz":
                    digest = hashlib.sha256()
                    for chunk in iter(lambda: stream.read(16 << 20), b""):
                        digest.update(chunk)
                    lora = digest.hexdigest()
                elif name == "tunix_checkpoint_meta.json":
                    meta = json.loads(stream.read())
        proc.stdout.read()
    if proc.returncode:
        raise SystemExit(f"gcloud storage cat {uri} failed ({proc.returncode})")
    return dict(members=members, lora_sha256=lora, meta=meta)


def archive_uris(run: str, model: str, ckpt: str) -> tuple[str, str]:
    base = f"{run_uri(run)}/checkpoints/{model}"
    return f"{base}/{ckpt}.tar.gz", f"{base}/sampler_weights/{ckpt}.tar.gz"


def check_weights_only(plan: Plan, d: Path, label: str):
    """Clone: the sampler archive is the training archive minus Adam (same LoRA bytes, same meta minus layouts)."""
    def verify():
        info = json.loads((d / "verified.json").read_text())
        training, sampler = archive_uris(info["run"], info["model"], info["ckpt"])
        t_meta, s_meta = describe(training), describe(sampler)
        cache = d / "weights_only.json"
        if cache.exists():
            old = json.loads(cache.read_text())
            if (old["training_md5"], old["sampler_md5"]) == (t_meta.get("md5_hash"), s_meta.get("md5_hash")):
                print(f"  {label}: weights-only proof cached ({cache})")
                return
        t, s = stream_archive(training), stream_archive(sampler)
        if set(t["members"]) != TRAINING_MEMBERS or set(s["members"]) != SAMPLER_MEMBERS:
            raise SystemExit(f"{label}: members {sorted(t['members'])} / {sorted(s['members'])}")
        if not t["lora_sha256"] or t["lora_sha256"] != s["lora_sha256"]:
            raise SystemExit(f"{label}: sampler LoRA {s['lora_sha256']} != training LoRA {t['lora_sha256']}")
        want = {k: v for k, v in t["meta"].items() if k != "optimizer_layouts"}
        if s["meta"] != want or s["meta"].get("format") != "tunix_backend_v2" or "lora_mix" in s["meta"]:
            raise SystemExit(f"{label}: sampler meta is not the training meta minus optimizer_layouts")
        proof = dict(training=training, sampler=sampler, training_md5=t_meta.get("md5_hash"),
                     sampler_md5=s_meta.get("md5_hash"), sampler_bytes=int(s_meta["size"]),
                     lora_sha256=t["lora_sha256"], training_members=t["members"], sampler_members=s["members"],
                     lora_config=s["meta"].get("lora_config"))
        cache.write_text(json.dumps(proof, indent=1) + "\n")
        print(f"  {label}: sampler archive = training archive minus optimizer_state.npz "
              f"({t['members']['optimizer_state.npz']} bytes); LoRA sha256 {t['lora_sha256']}")
    plan.check(verify, f"{label}: stream S's training + sampler archives: sampler members == "
                       f"{sorted(SAMPLER_MEMBERS)}, LoRA bytes identical, meta == training meta minus "
                       "optimizer_layouts")


# ---------------------------------------------------------------------------------------------------------------
# Tree
# ---------------------------------------------------------------------------------------------------------------

def reset_visits(tree: dict) -> dict:
    """Clone tree: visit counts back to a fresh tree's (puct_n {}, puct_T 0); states, values, puct_m kept.

    puct_m (best child value seen per expanded state) is kept: it is a fact about children still in the tree, and
    with n = 0 the sampler ignores it (Q = own value) until the state is expanded again, after which Q = max(old m,
    new child). (User/REVIEW: reset visit counts, keep states/values; puct_m is not named.)
    """
    out = dict(tree)
    out["puct_n"], out["puct_T"] = {}, 0
    return out


# ---------------------------------------------------------------------------------------------------------------
# Destination
# ---------------------------------------------------------------------------------------------------------------

class Plan(_Plan):
    def after_writes(self, fn, note):
        print(f"[verify{'' if self.mode == 'go' else ', not run'}] {note}", flush=True)
        if self.mode == "go":
            fn()


def branch(plan: Plan, mode: str, seed: int, batch: int, dest: str, stage: Path, py: str = sys.executable):
    if mode not in ("continue", "clone"):
        raise SystemExit(f"unknown mode {mode}")
    if seed not in SEEDS or batch < 1 or not DEST_RE.fullmatch(dest) or dest == seed_run(seed):
        raise SystemExit(f"bad branch: seed {seed} batch {batch} dest {dest!r}")
    label = f"{mode} s{seed}@{batch} -> {dest}"
    print(f"# {label}: mode {plan.mode}, stage {stage}")
    dest_uri = run_uri(dest)

    def refuse():
        if subprocess.run(gs("ls", f"{dest_uri}/"), capture_output=True).returncode == 0:
            raise SystemExit(f"{dest_uri} exists; refusing")
    plan.check(refuse, f"destination run must not exist: {dest_uri}")

    d = stage_source(plan, seed, batch, stage)
    if mode == "clone":
        check_weights_only(plan, d, label)
    info = lambda: json.loads((d / "verified.json").read_text())  # noqa: E731
    known = (d / "verified.json").exists()
    model, ckpt = (info()["model"], info()["ckpt"]) if known else ("<model>", f"{batch:06d}")
    dest_ckpt = ckpt if mode == "continue" else f"fresh-{batch:06d}"
    src_training, src_sampler = archive_uris(seed_run(seed), model, ckpt)
    dst_training = f"{dest_uri}/checkpoints/{model}/{dest_ckpt}.tar.gz"
    dst_sampler = f"{dest_uri}/checkpoints/{model}/sampler_weights/{ckpt}.tar.gz"
    weights_from = src_training if mode == "continue" else src_sampler

    # Registry: S's backup DB (one per source), cut to the session, model and TRAINING checkpoint K.
    out = stage / dest
    db = d / "source-tinker.db"
    if plan.mode != "dry":
        out.mkdir(parents=True, exist_ok=True)
    if not db.exists():
        plan.read(gs("cp", f"{run_uri(seed_run(seed))}/tinker-backup.db", db), f"s{seed}: trainer registry backup")
    registry = out / "tinker-backup.db"
    if not registry.exists():
        plan.local([py, "-c", "import json,sys; sys.path.insert(0, sys.argv[1]); "
                    "from tpu.science.circuit_weight_handoff import minimal_registry; "
                    "print(json.dumps(minimal_registry(*sys.argv[2:6])))",
                    ROOT, db, registry, model, ckpt], f"{dest}: minimal registry ({model}, {ckpt})")

    def registry_rows():
        with sqlite3.connect(f"file:{registry}?mode=ro", uri=True) as con:
            counts = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                      for t in ("sessions", "models", "checkpoints", "futures")}
            rows = con.execute("SELECT model_id, checkpoint_id, checkpoint_type, status FROM checkpoints").fetchall()
            text = json.dumps([con.execute(f"SELECT * FROM {t}").fetchall() for t in ("sessions", "models",
                                                                                     "checkpoints")])
        if counts != {"sessions": 1, "models": 1, "checkpoints": 1, "futures": 0} or \
                rows != [(info()["model"], info()["ckpt"], "TRAINING", "COMPLETED")]:
            raise SystemExit(f"registry {registry}: {counts} {rows}")
        for needle in (BUCKET, seed_run(seed), "gs://"):
            if needle in text:
                raise SystemExit(f"registry {registry} rows mention {needle!r}")
        print(f"  {dest}: registry {counts}, checkpoint {rows[0]}, no paths")
    plan.check(registry_rows, f"{dest}: minimal registry: 1 session, 1 model, 1 COMPLETED training checkpoint, no "
                              "futures, no bucket/run paths")

    logs = out / "client_log"
    tree_file = logs / tree_name(batch)

    def tree_text():
        text = (d / "tree.json").read_text()
        if mode == "continue":
            return text
        return json.dumps(reset_visits(json.loads(text)))

    plan.file(tree_file, tree_text, f"{dest}: S's step-{batch} tree " + (
        "byte for byte" if mode == "continue" else "with puct_n {} and puct_T 0 (states, values, puct_m kept)"))

    def tree_check():
        src, new = json.loads((d / "tree.json").read_text()), json.loads(tree_file.read_text())
        same = ("step", "states", "initial_states", "puct_m") + (("puct_n", "puct_T") if mode == "continue" else ())
        if any(src.get(k) != new.get(k) for k in same) or set(new) != set(src):
            raise SystemExit(f"{tree_file}: differs from the source beyond the visit counts")
        if mode == "clone" and (new["puct_n"] != {} or new["puct_T"] != 0):
            raise SystemExit(f"{tree_file}: visit counts not reset")
        print(f"  {dest}: tree {len(new['states'])} states, T {src['puct_T']} -> {new['puct_T']}, puct_n entries "
              f"{len(src['puct_n'])} -> {len(new['puct_n'])}, best C5 {best_c5(new)!r}")
    plan.check(tree_check, f"{dest}: tree == source except " + ("nothing" if mode == "continue" else "puct_n/puct_T"))

    def row():
        return dict(name=f"{batch:06d}", batch=batch, state_path=f"tinker://{model}/weights/{dest_ckpt}",
                    sampler_path=f"tinker://{model}/{ckpt}", branch_source=info()["ledger_row"]["state_path"],
                    branch_mode=mode)
    ledger = logs / f"member_{MEMBER}" / "checkpoints.jsonl"
    plan.file(ledger, lambda: json.dumps(row()) + "\n",
              f"{dest}: ledger, one row: batch {batch} -> {model}/{dest_ckpt} + sampler {ckpt}")
    plan.file(logs / "global_step.json", lambda: json.dumps({"global_step": batch}) + "\n", f"global step {batch}")

    def provenance():
        src = info()
        weights = dict(source_archive=weights_from, dest_archive=dst_training, dest_sampler=dst_sampler,
                       optimizer="S's Adam state (archive copied byte for byte)" if mode == "continue" else
                       "fresh: archive has no optimizer_state.npz, so TunixBackend.load_checkpoint keeps the new "
                       "slot's initial optimizer (count 0, zero moments)")
        if mode == "clone":
            weights["proof"] = json.loads((d / "weights_only.json").read_text())
        new_tree = json.loads(tree_file.read_text())
        return json.dumps(dict(
            mode=mode, dest_run=dest, dest=dest_uri, member=MEMBER, batch=batch, source_seed=seed, source=src,
            weights=weights, registry=dict(source=f"{run_uri(seed_run(seed))}/tinker-backup.db", model=model,
                                           checkpoint=ckpt),
            tree=dict(file=tree_name(batch), sha256=hashlib.sha256(tree_file.read_bytes()).hexdigest(),
                      source_sha256=src["tree_sha256"], puct_T=new_tree["puct_T"],
                      puct_n_entries=len(new_tree["puct_n"]),
                      rule="as is" if mode == "continue" else "puct_n {} and puct_T 0; states, values, puct_m kept"),
            metrics="none copied: S's rows 0..K-1 stay in S (step-K best above)",
            time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), indent=1) + "\n"
    plan.file(logs / "branch_setup.json", provenance, f"{dest}: provenance")

    plan.write(gs("cp", "--if-generation-match=0", weights_from, dst_training),
               f"{dest}: trainer archive ({'LoRA + Adam' if mode == 'continue' else 'LoRA only'}, server-side copy)")
    plan.write(gs("cp", "--if-generation-match=0", src_sampler, dst_sampler), f"{dest}: sampler archive")
    plan.write(gs("cp", "--if-generation-match=0", registry, f"{dest_uri}/tinker-backup.db"), f"{dest}: registry")
    for rel in (f"member_{MEMBER}/checkpoints.jsonl", tree_name(batch), "global_step.json", "branch_setup.json"):
        plan.write(gs("cp", "--if-generation-match=0", logs / rel, f"{dest_uri}/client/tinker_log/{dest}/{rel}"),
                   f"{dest}: client log {rel}")

    def copied():
        for src_uri, dst_uri in ((weights_from, dst_training), (src_sampler, dst_sampler)):
            a, b = describe(src_uri), describe(dst_uri)
            if not a.get("md5_hash") or (a.get("md5_hash"), a.get("size")) != (b.get("md5_hash"), b.get("size")):
                raise SystemExit(f"{dst_uri} ({b.get('md5_hash')}) is not a copy of {src_uri} ({a.get('md5_hash')})")
        print(f"  {dest}: archives at the destination match their sources (md5, size)")
    plan.after_writes(copied, f"{dest}: destination archives have the sources' md5 and size")


# ---------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------

def read_c5(seeds, batch: int, stage: Path) -> dict[int, float]:
    plan = Plan("prepare")
    c5 = {}
    for seed in seeds:
        d = stage_source(plan, seed, batch, stage)
        c5[seed] = json.loads((d / "verified.json").read_text())["best_c5"]
    return c5


def split_main(x) -> int:
    seeds = tuple(int(s) for s in x.seeds.split(",")) if x.seeds else SEEDS
    if x.c5:
        c5 = {}
        for spec in x.c5:
            seed, _, value = spec.partition("=")
            c5[int(seed)] = float(value)
    else:
        c5 = read_c5(seeds, x.batch, Path(x.stage))
    total = PRUNE_STEPS if x.arm == "prune-bottom" else CLONE_SLOTS
    rows = allocate(c5, total, cap=(SEED_STEP_CAP - x.batch) if x.arm == 'prune-bottom' else None)
    if x.arm == 'clone-top':
        # user 2026-11-17: EVEN split, each top-3 leader gets CLONE_SLOTS // TOP copies (the one-bit shares above are
        # printed for reference only; they put 5 of 6 copies on a clear leader)
        for r in rows:
            r['n'] = CLONE_SLOTS // TOP
    print(f"# best C5 after {x.batch} steps (lower is better): " +
          ", ".join(f"s{s} {c5[s]:.12f}" for s in rank(c5)))
    print(f"# {x.arm}: top {TOP}, one-bit entropic beta, cap {SEED_STEP_CAP} steps per seed (prune), {total} {'steps' if x.arm == 'prune-bottom' else 'copies'} "
          "by largest remainder")
    for r in rows:
        print(f"  s{r['seed']}: C5 {r['c5']:.12f} gap {r['gap']:.3e} w {r['w']:.4f} -> {r['n']}")
    print("# commands (setup dry by default: add --prepare, then --go; profiles: add --write):")
    targets = [t for t in rank(c5) if t not in {r['seed'] for r in rows}]  # clone-top: the non-top slots, best first
    for r in rows:
        s, n = r["seed"], r["n"]
        if x.arm == "prune-bottom":
            if n == 0:
                print(f"  s{s}: 0 extra steps -> stops at {x.batch}")
                continue
            dest = f"rebut-seedctl-erdos-qwen-prune-s{s}"
            print(f"  python tpu/seedctl_branch.py continue --source {s} --batch {x.batch} --dest {dest}")
            print(f"  python tpu/seedctl_branch_profiles.py --mode continue --source {s} --batch {x.batch} "
                  f"--dest {dest} --epochs {x.batch + n} --hw <v5p16>")
        else:
            # clone-top (user 2026-11-17): each copy overwrites one non-top slot and runs with THAT slot's seed (engine
            # seeds seed*1000+..., LoRA-seed label), so copies of one leader sample differently and every slot keeps
            # its seed identity. Fresh optimizer + PUCT visit counts reset come from `clone`.
            for j in range(n):
                target = targets.pop(0)
                dest = f"rebut-seedctl-erdos-qwen-clonetop-s{target}"
                print(f"  slot s{target} <- clone of s{s}")
                print(f"  python tpu/seedctl_branch.py clone --source {s} --batch {x.batch} --dest {dest}")
                print(f"  python tpu/seedctl_branch_profiles.py --mode clone --source {s} --batch {x.batch} "
                      f"--dest {dest} --epochs {x.batch + CLONE_STEPS} --label {target} --hw <v5p16>")
    if x.arm == "clone-top":
        print(f"  (the top {TOP} themselves continue as their own runs to {x.batch + CLONE_STEPS})")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("split", help="w split of the top 3 at the cut (reads trees read-only, or --c5)")
    sp.add_argument("--arm", choices=("prune-bottom", "clone-top"), required=True)
    sp.add_argument("--batch", type=int, default=5)
    sp.add_argument("--seeds", default="", help="comma list (default 1-9)")
    sp.add_argument("--c5", action="append", default=[], metavar="SEED=C5", help="skip GCS; give every seed")
    sp.add_argument("--stage", default=str(STAGE))
    for name in ("continue", "clone"):
        bp = sub.add_parser(name)
        bp.add_argument("--source", type=int, required=True, choices=SEEDS)
        bp.add_argument("--batch", type=int, required=True)
        bp.add_argument("--dest", required=True)
        bp.add_argument("--stage", default=str(STAGE))
        mode = bp.add_mutually_exclusive_group()
        mode.add_argument("--prepare", action="store_true", help="reads, checks and local steps; print the writes")
        mode.add_argument("--go", action="store_true", help="also perform the GCS writes (create-only)")
    x = ap.parse_args(argv)
    if x.cmd == "split":
        return split_main(x)
    plan = Plan("go" if x.go else "prepare" if x.prepare else "dry")
    branch(plan, x.cmd, x.source, x.batch, x.dest, Path(x.stage))
    print("# then: write the profiles (tpu/seedctl_branch_profiles.py --write), add the discovery rows it prints, "
          "and launch the trainer + farm profiles.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
