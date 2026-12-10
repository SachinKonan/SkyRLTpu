#!/usr/bin/env bash
# Launch one Inkling-2-Small Erdős run on Tinker (client on della-vis1, grading on the gradefarm hosts).
# Usage: launch_run.sh RUN_NAME NUM_STEPS [LORA_SEED]
# Settings mirror the live Erdős merge runs (profile rebut-merge-erdos-muse-a client env) except the Tinker/Inkling
# specifics: model, renderer + effort, client-side thinking cap, lr 2e-5 (v3, 2026-11-17), gradefarm-only seeded 1000 s grading.
set -euo pipefail
{  # whole script in one block: bash parses it all before running, so replacing this file mid-run (deploy) is safe
NAME=$1; STEPS=$2; LORA_SEED=${3:-1}
CODE=/scratch/gpfs/ZHUANGL/sk7524/tinker-inkling/code
PY=/scratch/gpfs/ZHUANGL/sk7524/tinker-inkling/venv/bin/python
# LAUNCH_RUN_ROOT / LAUNCH_DRY=1: test the whole env setup in a scratch root and stop before the client starts.
RUN=${LAUNCH_RUN_ROOT:-/scratch/gpfs/ZHUANGL/sk7524/tinker-inkling-runs}/$NAME
REG=/scratch/gpfs/ZHUANGL/sk7524/tinker-inkling/ops/registry.json
mkdir -p "$RUN"
# Code pinning: the first launch records the deployed snapshots in $RUN/code.pin; every later (re)start of this run
# execs the PINNED copy of this script with the pinned client code, so a deploy never changes a running experiment.
# (A clone gets its source seed's pin from grid.py.) Delete code.pin only to move a run to new code on purpose.
PIN="$RUN/code.pin"
if [ -z "${LAUNCH_PINNED:-}" ]; then
  if [ ! -f "$PIN" ]; then
    if [[ "${TTD_RECIPE:-}" == newenvs || "${TTD_RECIPE:-}" == qubit-fix ]]; then
      # qubit-fix (2026-12-10) pins the parallel-v3 grader commit's frozen tree (QUBIT_FROZEN) the same way.
      # New-env campaign (envs, 2026-11-28): client code = the campaign's FROZEN SkyRL tree + its discover submodule
      # (NEWENVS_FROZEN), so prompts, cue, extra rule and grader hashes are the on-prem runs'. That tree has no
      # tpu/tinker_inkling, so this launcher and its helpers are snapshotted into the run dir (PIN_LAUNCH_DIR).
      if [[ "$TTD_RECIPE" == qubit-fix ]]; then F=$(readlink -f "${QUBIT_FROZEN:?TTD_RECIPE=qubit-fix needs QUBIT_FROZEN}")
      else F=$(readlink -f "${NEWENVS_FROZEN:?TTD_RECIPE=newenvs needs NEWENVS_FROZEN}"); fi
      [ -f "$F/tpu/run_ttd_ensemble.py" ] && [ -d "$F/third_party/discover/ttt_discover" ] \
        || { echo "refused: $F is not a SkyRL tree with third_party/discover"; exit 2; }
      SRC=$(dirname "$(readlink -f "$0")")
      mkdir -p "$RUN/launcher"
      cp "$SRC/launch_run.sh" "$SRC/diag_run.py" "$SRC/portmap.py" "$SRC/write_registry.py" "$RUN/launcher/"
      printf 'PIN_SKYRL=%s\nPIN_DISCOVER=%s\nPIN_LAUNCH_DIR=%s\n' "$F" "$(readlink -f "$F/third_party/discover")" \
        "$RUN/launcher" > "$PIN.tmp"
    else
      REL=$(readlink -f "$CODE/current")   # one read of the release link: skyrl and discover always from the same deploy
      printf 'PIN_SKYRL=%s\nPIN_DISCOVER=%s\n' "$(readlink -f "$REL/skyrl")" "$(readlink -f "$REL/discover")" > "$PIN.tmp"
    fi
    mv "$PIN.tmp" "$PIN"
  fi
  PIN_LAUNCH_DIR=""
  # shellcheck disable=SC1090
  . "$PIN"
  PIN_LAUNCH_DIR="${PIN_LAUNCH_DIR:-$PIN_SKYRL/tpu/tinker_inkling}"
  [ -f "$PIN_LAUNCH_DIR/launch_run.sh" ] && [ -d "$PIN_DISCOVER/ttt_discover" ] \
    || { echo "[launch_run] pinned code missing: $PIN_LAUNCH_DIR / $PIN_DISCOVER"; exit 1; }
  echo "[launch_run] code pinned: $PIN_SKYRL $PIN_DISCOVER (launcher $PIN_LAUNCH_DIR)"
  export LAUNCH_PINNED=1 PIN_SKYRL PIN_DISCOVER PIN_LAUNCH_DIR
  exec /bin/bash "$PIN_LAUNCH_DIR/launch_run.sh" "$@"
fi
WT=$PIN_SKYRL
DISC=$PIN_DISCOVER
LDIR="${PIN_LAUNCH_DIR:-$WT/tpu/tinker_inkling}"
O=/scratch/gpfs/ZHUANGL/sk7524/tinker-inkling/ops
if [[ "${TTD_RECIPE:-}" == newenvs || "${TTD_RECIPE:-}" == qubit-fix ]]; then
  # The Inkling client needs two run_ttd_ensemble.py changes (67a422ed: '|' model-spec separator for the Mini id;
  # edef388b: no Ray connect for tpu.science.training_env envs = AHC). Refuse a frozen tree without them rather than
  # start a run that parses the model id wrong or hangs on Ray.
  grep -q 'split("|" if "|" in spec else ":")' "$WT/tpu/run_ttd_ensemble.py" \
    || { echo "refused: $WT/tpu/run_ttd_ensemble.py lacks the '|' model-spec parse (67a422ed)"; exit 2; }
  grep -q 'tpu.science.training_env" and os.environ.get("RAY_ADDRESS")' "$WT/tpu/run_ttd_ensemble.py" \
    || { echo "refused: $WT/tpu/run_ttd_ensemble.py connects to Ray for science envs (needs edef388b)"; exit 2; }
fi

# Tinker key from ~/.bashrc (never printed).
# TINKER_KEY=2 (user 2026-11-25): the second key (TINKER_API_KEY_2, the user's other org) -- its own free-tier training
# slots. A run's checkpoints live in the org that wrote them, so a run must keep the same key for its whole life.
if [[ "${TINKER_KEY:-1}" =~ ^([2-9]|TAI|HARISH|KARTHU|JON)$ ]]; then  # TINKER_KEY=N -> TINKER_API_KEY_N (key 3, TAI, HARISH added 2026-11-25)
  export TINKER_API_KEY="$(bash -ic "printf %s \"\$TINKER_API_KEY_${TINKER_KEY}\"" 2>/dev/null)"
else
  export TINKER_API_KEY="$(bash -ic 'printf %s "$TINKER_API_KEY"' 2>/dev/null)"
fi
[ -n "$TINKER_API_KEY" ] || { echo "no TINKER_API_KEY"; exit 1; }
unset TINKER_BASE_URL TTD_M0_BASE_URL

# Grading registry. Default: the 6 gradefarm hosts through the local SSH forwards (tunnel_loop.sh).
# GRADE_FARMS=ink (user 2026-11-25): the dedicated Inkling v6e-128 bf0y farms (built by the train-faster session,
# hash 2bb4ee34, listed only here) through tunnel_ink.sh's forwards 127.0.0.1:278NN, one per farm in ink-farms.json.
GRADE_FARMS="${GRADE_FARMS:-gradefarm}"
# GRADE_FARMS=inkc (user 2026-11-25): circuit (placement) farms for Inkling circuit runs -- list INKC_FARMS_JSON (default
# ink-circuit-farms.json; the shared temp list ink-circuit-farms-temp.json until the dedicated 9la0 farms are up),
# forwards 127.0.0.1:(27880+i) from tunnel_ink.sh run with INK_FARMS=<list> PORT_BASE=27880.
PORT_BASE=27870
if [[ "$GRADE_FARMS" == ink ]]; then
  REG=/scratch/gpfs/ZHUANGL/sk7524/tinker-inkling/ops/registry-ink.json
  INK_FARMS_JSON=/scratch/gpfs/ZHUANGL/sk7524/rq4-local/tvg/inkling/ink-farms.json
  [ -f "$INK_FARMS_JSON" ] || { echo "refused: $INK_FARMS_JSON missing"; exit 2; }
elif [[ "$GRADE_FARMS" == v5p ]]; then
  # GRADE_FARMS=v5p (user OK 2026-11-26 00:00Z via train-faster): train-faster's idle v5p/1zmn Erdős math farms (registry
  # farms-v5p.json, kept fresh by their registry_sync) through tunnel-v5p's forwards 127.0.0.1:(28000+i). They ship the
  # slim math-only grader (hash over SKYRL_GRADER_HASH_FILES = 57cc0755); needs the tfsci snapshot's grading_transport.
  REG=/scratch/gpfs/ZHUANGL/sk7524/tinker-inkling/ops/registry-v5p.json PORT_BASE=28000
  # 2026-11-27 (train-faster): use farms-v6emath.json = the same slim math farms restricted to v6e. farms-v5p.json now
  # also gets v5p-128 math slices, where timed Erdős searches score differently; Inkling Erdős grades stay v6e-only.
  INK_FARMS_JSON=/scratch/gpfs/ZHUANGL/sk7524/rq4-local/tvg/farms-v6emath.json
  export SKYRL_GRADER_HASH_FILES=__init__.py,cgroup_limits.py,core_pool.py,cpu_slots.py,farm_resources.py,grading_dedup.py,grading_transport.py,math_grade.py,math_runner.py,placement_resources.py,placement_runtime.py,rewards.py,routing_resources.py,unit.py,worker.py
elif [[ "$GRADE_FARMS" == inkc ]]; then
  REG=/scratch/gpfs/ZHUANGL/sk7524/tinker-inkling/ops/registry-inkc.json PORT_BASE=27880
  INK_FARMS_JSON="${INKC_FARMS_JSON:-/scratch/gpfs/ZHUANGL/sk7524/rq4-local/tvg/inkling/ink-circuit-farms.json}"
  [ -f "$INK_FARMS_JSON" ] || { echo "refused: $INK_FARMS_JSON missing"; exit 2; }
elif [[ "$GRADE_FARMS" == qubit ]]; then
  # GRADE_FARMS=qubit (2026-12-10): train-faster's parallel-v3 routing farms (list QUBIT_FARMS_JSON), tunnel ports 28401..
  REG=$O/registry-qubit.json PORT_BASE=28400
  INK_FARMS_JSON="${QUBIT_FARMS_JSON:?GRADE_FARMS=qubit needs QUBIT_FARMS_JSON}"
  [ -f "$INK_FARMS_JSON" ] || { echo "refused: $INK_FARMS_JSON missing"; exit 2; }
elif [[ "$GRADE_FARMS" == newenvs-kakeya || "$GRADE_FARMS" == newenvs-ahc || "$GRADE_FARMS" == newenvs-janestreet ]]; then
  # New-env grading (envs, 2026-11-28): Kakeya on the grading-only egl3 kgfarms (tunnel-newenvs kakeya, 28101..),
  # AHC on the 6iuv AHC farms (tunnel-newenvs ahc, 28201..). Same sticky ports as the tunnel (write_registry.py).
  NL=/scratch/gpfs/ZHUANGL/sk7524/rq4-local/newproblems/launch/discovery
  REG=$O/registry-${GRADE_FARMS}.json
  # Jane Street (envs 2026-11-28): the JS TPU graders listed in js-farms.json, tunnel ports 28301.. (tunnel-newenvs janestreet).
  if [[ "$GRADE_FARMS" == newenvs-kakeya ]]; then INK_FARMS_JSON=$NL/ink-kakeya-farms.json PORT_BASE=28100
  elif [[ "$GRADE_FARMS" == newenvs-janestreet ]]; then INK_FARMS_JSON=$NL/js-farms.json PORT_BASE=28300
  else INK_FARMS_JSON=$NL/farms-newenvs-ahc.json PORT_BASE=28200; fi
  [ -f "$INK_FARMS_JSON" ] || { echo "refused: $INK_FARMS_JSON missing"; exit 2; }
fi
if [[ "$GRADE_FARMS" == newenvs-* || "$GRADE_FARMS" == qubit ]]; then
  python3 "$LDIR/write_registry.py" "$INK_FARMS_JSON" "$REG" "$PORT_BASE"
else python3 - "$REG" "$GRADE_FARMS" "${INK_FARMS_JSON:-}" "$PORT_BASE" <<'PY'
import json, os, sys, time
reg, which = sys.argv[1], sys.argv[2]
if which in ('ink', 'inkc', 'v5p'):
    farms = json.load(open(sys.argv[3]))
    farms = farms.get('farms', farms) if isinstance(farms, dict) else farms
    farms = [dict(name=f['name'], url=f'http://127.0.0.1:{int(sys.argv[4]) + i}', ok=True, tunnel_ok=True, health='healthy')
             for i, f in enumerate(sorted(farms, key=lambda f: f['name']), start=1)]
else:
    farms = [dict(name=f'gradefarm-harish-{i}', url=f'http://127.0.0.1:2786{i}', ok=True, tunnel_ok=True, health='healthy')
             for i in range(1, 7)]
tmp = reg + '.tmp%d' % os.getpid(); json.dump(dict(time=time.time(), farms=farms), open(tmp, 'w')); os.replace(tmp, reg)
print(f'[launch_run] grading registry {reg}: {len(farms)} farms')
PY
fi
NFARMS=$(python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))['farms']))" "$REG")

export PYTHONPATH="$DISC:$WT:$WT/tpu"
export HF_HOME=/scratch/gpfs/ZHUANGL/sk7524/.cache/hf UV_CACHE_DIR=/scratch/gpfs/ZHUANGL/sk7524/.cache/uv
export WANDB_MODE=offline WANDB_PROJECT=tinker-inkling-erdos WANDB_CACHE_DIR=/scratch/gpfs/ZHUANGL/sk7524/.cache/wandb
export TTD_RUN_DIR="$RUN" EXPERIMENT_NAME="$NAME" SKYRL_RUN_ID="$NAME"

# --- model / sampling (Inkling) ---
export TTD_ENSEMBLE_MODELS="thinkingmachines/Inkling-2-Small:tml_v0:inkling" TTD_ALLOW_SINGLE_MEMBER=1
export TTD_INKLING_EFFORT="${TTD_INKLING_EFFORT:-0.8}" TTD_ANSWER_ONLY_CODE=1 TTD_ANSWER_MODEL_FAMILY=inkling
export TTD_NATIVE_THINKING_BUDGET=0 TTD_QWEN_TWO_PHASE=0 TTD_MIN_THINK_TOKENS=0
# v3 budget (user 2026-11-17, after v2 stalled with thinking squeezed to ~15k): a FIXED 24,000-token thinking budget
# plus a 10,000-token answer (34,000 generated) on top of the prompt, in a 65,536 (64k) context. Prompts up to ~31k fit with
# full thinking; only a longer prompt shrinks thinking (FIT=1), never the answer. (v2 was 32,768 total, 10k answer.)
export CONTEXT_WINDOW=65536 TTD_M0_CONTEXT_WINDOW=65536 TTD_M0_TRAIN_MAX_SEQ=65536 TTD_M0_PHASE1_MAX_TOKENS=65536
export TTD_FIXED_TOTAL_TOKENS=34000 TTD_FIXED_THINK_TOKENS=24000 TTD_FIXED_BUDGET_FIT=1
# answer rules in the prompt (code only, compact, solver note; client env.py): v2 only. v3 = pilot prompt (off).
export TTD_ERDOS_ANSWER_RULES=0

# --- TTD_MODEL=gptoss (user 2026-11-18): gpt-oss-120b, the 32K-context variant ONLY (train $0.737/M; the
# :peft:131072 variant trains at $2.33/M), TTT-Discover's own setup: "high" reasoning, prompt + thinking <= 26,000
# tokens (phase 1), the answer gets the rest of the 32,768 context (>= ~6.7k; phase 2 forces the final channel when
# thinking runs out). No fixed think/answer budget (that is the Inkling completer's). Code only from the final channel.
if [[ "${TTD_MODEL:-inkling}" == gptoss ]]; then
  export TTD_ENSEMBLE_MODELS="openai/gpt-oss-120b:gpt_oss_high_reasoning:gptoss" TTD_ANSWER_MODEL_FAMILY=gptoss
  export CONTEXT_WINDOW=32768 TTD_M0_CONTEXT_WINDOW=32768 TTD_M0_TRAIN_MAX_SEQ=32768 TTD_M0_PHASE1_MAX_TOKENS=26000
  export TTD_FIXED_TOTAL_TOKENS=0 TTD_FIXED_THINK_TOKENS=0 TTD_FIXED_BUDGET_FIT=0
  unset TTD_INKLING_EFFORT
  [[ "$TTD_ENSEMBLE_MODELS" == openai/gpt-oss-120b:* && "$CONTEXT_WINDOW" == 32768 ]] || { echo "refused: gpt-oss must be the 32K model"; exit 2; }
# --- TTD_MODEL=mini (user 2026-11-25): Inkling-2-Mini, the FREE Tinker variant ONLY ($0 sample/train, 64K context,
# rate-limited; the paid ids bill $0.50/M sample). Same tml_v0 format, completer and budgets as Inkling-2-Small
# (24k thinking + 10k answer, 65,536 context = the free variant's max). '|' separates the spec because the id has ':'.
elif [[ "${TTD_MODEL:-inkling}" == mini ]]; then
  export TTD_ENSEMBLE_MODELS="thinkingmachines/Inkling-2-Mini:peft:65536:free|tml_v0|inkling"
  [[ "$TTD_ENSEMBLE_MODELS" == "thinkingmachines/Inkling-2-Mini:peft:65536:free|"* ]] || { echo "refused: mini must be the free variant"; exit 2; }
elif [[ "${TTD_MODEL:-inkling}" != inkling ]]; then
  echo "refused: unknown TTD_MODEL=$TTD_MODEL"; exit 2
fi

# --- training (same as the Erdős runs except lr) ---
export GROUPS_PER_BATCH="${GROUPS_PER_BATCH:-16}" GROUP_SIZE="${GROUP_SIZE:-32}" NUM_EPOCHS="$STEPS" SAVE_EVERY=1
export LEARNING_RATE="${LEARNING_RATE:-2e-5}" LORA_RANK=32 KL_PENALTY_COEF="${KL_PENALTY_COEF:-0}" TTD_KL_MEASURE_EVERY=0 TTD_WARMUP_FB=0
export TTD_LOSS_FN=importance_sampling TTD_ADV_ESTIMATOR=piecewise_valid_entropic_centered TTD_ADV_PIECEWISE_ALPHA=1.0
# v3 = pilot behaviour: zero-reward rollouts cut off at the budget are dropped from training (v2 trained them at 0)
export TTD_REJECT_TRUNCATED=1 TTD_EXPLICIT_LORA_SEED=1 TTD_M0_LORA_SEED="$LORA_SEED" TTD_INIT_STATE_SEED="$LORA_SEED"
export TTD_ERDOS_RECORD=0.3808563 TTD_ERDOS_CVXPY_SOLVERS="CLARABEL, SCS, OSQP, HIGHS, SCIPY"
export TTD_ELITE_SLOTS=2 TTD_ERDOS_PROMPT=v2 TTD_CROSS_WEIGHT=0 TTD_FLATLINE_STOP=0 TTD_RESTART_RATIO=0
export TTD_FB_GROUPS_PER_REQUEST=4 TTD_OPTIM_EARLY=1
export TTD_LEAGUE_PIPELINE=1 TTD_RESUME_STRICT=1 TTD_MAX_CONSEC_TRAIN_ERR=1 TTD_DISABLE_WANDB_TABLES=1
export TTD_SAMPLING_PROGRESS_TIMEOUT=-1 TTD_ENV=erdos_min_overlap TTD_PROBLEM_TYPE= TTD_FCALGO_MAX_CASES=0

# --- grading: gradefarm only, seeded, 1000 s, prompt says 1 CPU ---
export TTD_SAFE_GRADE_MAX_WORKERS=512  # client-side grading concurrency (default 64 throttled probe2 to ~8 waves)
export TTD_EVAL_BACKEND=farm EVAL_TIMEOUT="${EVAL_TIMEOUT:-1100}" NUM_CPUS_PER_TASK=1 TTD_RAY_PAYLOAD=0
export TTD_GRADE_SEED="$(python3 -c "import hashlib,sys; print(int(hashlib.sha256(sys.argv[1].encode()).hexdigest()[:8],16) % 2**31)" "$NAME")"
export TTD_GRADE_BUDGET_S="${TTD_GRADE_BUDGET_S:-1000}" TTD_ERDOS_PROMPT_CPUS=1
# How long a rollout waits for its grade (queue + run) before it counts as a 0-reward failure. The 8000 s default
# can expire in a long queue (15 clients x 512 programs on ~1000 slots) and would train on fake zeros; 48 h means it
# never fires in practice. A lost request is handled by the watchdog instead (restart after 6 h with grades pending).
export TTD_GRADE_WAIT_TIMEOUT=172800
unset SKYRL_GRADING_URL
# OPEN_GRADING_K (2026-12-10): farms one client may use at once (default: every listed farm). Concurrent seeds sharing
# farms must use the SAME K: a seed launched after the list grew (K=44 vs 12) took nearly all slots in its first step.
OPEN_K="${OPEN_GRADING_K:-$NFARMS}"
export SKYRL_GRADING_LOCAL_SLOTS=0 SKYRL_OPEN_GRADING=1 SKYRL_GRADING_REGISTRY="$REG" SKYRL_OPEN_GRADING_K="$OPEN_K"
# The transport's one httpx pool has 256 connections, shared by every open farm's request window (default 32 each).
# With many farms (circuit: 66) thousands of requests queue in that pool and httpcore's O(queue x connections) assignment
# scan eats the whole event loop -> ConnectTimeouts, no grades (2026-11-26 04:xxZ, py-spy: 99% in
# _assign_requests_to_connections). Keep windows x farms <= ~240; 8 farms keep the old 32.
if [[ -z "${SKYRL_OPEN_GRADING_HTTP_CONCURRENCY:-}" ]] && (( OPEN_K > 8 )); then   # windows per farm in use (K)
  export SKYRL_OPEN_GRADING_HTTP_CONCURRENCY=$(( 240 / OPEN_K > 1 ? 240 / OPEN_K : 1 ))
fi
export SKYRL_GRADING_FAMILIES='{"math": {"cpus": 1, "memory_gib": 1, "memory_max_gib": 2, "slots_per_host": 1}}'

# --- TTD_RECIPE=tvg (user 2026-11-25): the train-faster tvg Qwen/Muse Erdős recipe (profiles rebut-seedctl-erdos-qwen-s1,
# rebut-v6e128-erdos-muse-seed1, gen-profiles tvg-erdos-*-gen-s*): 28,672 context, prompt + thinking <= 22,528 (phase 1),
# answer = the rest; prompt v2 with ITS defaults (record 0.3808586, 2 CPUs, default solver line, no seed rule); plain
# run() grading (no seed/budget wrapper), 2 CPUs per program, no evaluate_erdos_solution alias; no elite slots. Model
# specifics (Inkling renderer + effort) and lr/KL/LoRA come from the run's own settings.
# TTD_RECIPE=tvg-a10k (user 2026-11-25): tvg with a 10k answer -- thinking budget unchanged (prompt + thinking <= 22,528),
# context 32,768 so the answer gets ~10.2k instead of ~6.1k (Inkling programs outgrew 6k: 45% cut off by step 15) -- and
# cut-off rollouts TRAIN as reward-0 failures (TTD_REJECT_TRUNCATED=0) so the model gets feedback for over-long answers.
# TTD_RECIPE=tvg-fix (user 2026-11-25): tvg-a10k but a FIXED thinking budget: 22,000 thinking + 10,000 answer whatever the
# prompt length (in tvg the prompt eats thinking: parents with ~7k-token code left ~15k, the squeeze that stalled the
# Inkling-2-Small v2 runs), in a 65,536 context (the free variant's max; FIT=1 only if a prompt ever passes ~33k).
if [[ "${TTD_RECIPE:-}" == tvg || "${TTD_RECIPE:-}" == tvg-a10k || "${TTD_RECIPE:-}" == tvg-fix ]]; then
  export CONTEXT_WINDOW=28672 TTD_M0_CONTEXT_WINDOW=28672 TTD_M0_TRAIN_MAX_SEQ=28672 TTD_M0_PHASE1_MAX_TOKENS=22528
  export TTD_FIXED_TOTAL_TOKENS=0 TTD_FIXED_THINK_TOKENS=0 TTD_FIXED_BUDGET_FIT=0
  if [[ "$TTD_RECIPE" == tvg-a10k || "$TTD_RECIPE" == tvg-fix ]]; then
    export CONTEXT_WINDOW=32768 TTD_M0_CONTEXT_WINDOW=32768 TTD_M0_TRAIN_MAX_SEQ=32768 TTD_REJECT_TRUNCATED=0
    export TTD_ERDOS_LINE_LIMIT="${TTD_ERDOS_LINE_LIMIT:-600}"  # prompt states the answer limit (~7,500 tokens of ~10.2k)
  fi
  if [[ "$TTD_RECIPE" == tvg-fix ]]; then
    export CONTEXT_WINDOW=65536 TTD_M0_CONTEXT_WINDOW=65536 TTD_M0_TRAIN_MAX_SEQ=65536 TTD_M0_PHASE1_MAX_TOKENS=65536
    export TTD_FIXED_THINK_TOKENS=22000 TTD_FIXED_TOTAL_TOKENS=32000 TTD_FIXED_BUDGET_FIT=1
  fi
  unset TTD_ERDOS_RECORD TTD_ERDOS_CVXPY_SOLVERS TTD_GRADE_SEED TTD_GRADE_BUDGET_S
  export TTD_ERDOS_PROMPT_CPUS=2 NUM_CPUS_PER_TASK=2 TTD_ELITE_SLOTS=0 TTD_ERDOS_EVAL_ALIAS=0 TTD_STATE_PROMPT_LEGACY=1
  export SKYRL_GRADING_FAMILIES='{"math": {"cpus": 2, "memory_gib": 4, "memory_max_gib": 8, "slots_per_host": 1}}'
# --- TTD_RECIPE=circuit-fix (user 2026-11-25, relayed): Inkling circuit = the Erdős Mini recipe (fixed 22,000 thinking +
# 10,000 answer in 65,536, a length rule in the prompt, cut-offs trained as reward 0, lr/KL/LoRA from the run) with the tvg
# circuit TASK (profiles tvg-circuit-*-train-s1): science_placement, ibm8-proxy-v1 suite, fast_proxy_v1 helper, the
# abuplace/xplace three starts, one empty root (no seeded start states), grading 1 CPU / 4 GiB per case on placement farms
# (cpu300-4g-v1 runtime). Advantage = the Erdős runs' estimator (piecewise_valid_entropic_centered, alpha 1.0).
elif [[ "${TTD_RECIPE:-}" == circuit-fix ]]; then
  export TTD_ENV=science_placement TTD_PROBLEM_TYPE=placement
  export SCIENCE_PLACEMENT_SUITE=ibm8-proxy-v1 SCIENCE_PLACEMENT_HELPER=fast_proxy_v1 SCIENCE_PLACEMENT_STARTS=abuplace-xplace-three-starts-v1
  export SCIENCE_PLACEMENT_BACKEND=cpu SCIENCE_PLACEMENT_RUNTIME=cpu300-4g-v1 SCIENCE_PLACEMENT_SLOTS_PER_HOST=1
  export SCIENCE_PLACEMENT_CPUS_PER_CASE=1 SCIENCE_PLACEMENT_MEMORY_GIB=4
  export CONTEXT_WINDOW=65536 TTD_M0_CONTEXT_WINDOW=65536 TTD_M0_TRAIN_MAX_SEQ=65536 TTD_M0_PHASE1_MAX_TOKENS=65536
  export TTD_FIXED_THINK_TOKENS=22000 TTD_FIXED_TOTAL_TOKENS=32000 TTD_FIXED_BUDGET_FIT=1 TTD_REJECT_TRUNCATED=0
  export TTD_PROMPT_EXTRA_RULE="${TTD_PROMPT_EXTRA_RULE:-Answer length: your final program must be at most ~600 lines (about 7,500 tokens); a longer answer is cut off and scores nothing.}"
  export TTD_EVAL_BACKEND=local EVAL_TIMEOUT=172800 NUM_CPUS_PER_TASK=4 TTD_ELITE_SLOTS=0 TTD_MIN_VALID_PER_GROUP=0
  unset TTD_ERDOS_RECORD TTD_ERDOS_CVXPY_SOLVERS TTD_GRADE_SEED TTD_GRADE_BUDGET_S TTD_INIT_STATE_SEED TTD_ERDOS_PROMPT
  export SKYRL_GRADING_FAMILIES='{"placement": {"cpus": 1, "memory_gib": 4, "slots_per_host": 1}}'
  # No trainer ingress: a dead URL only makes science evaluate() take the transport path (farm-list refreshes from it
  # fail quietly; grades go to the open-grading registry farms). No Ray (run_ttd_ensemble skips connect without RAY_ADDRESS).
  export SKYRL_GRADING_URL=http://127.0.0.1:9 SCIENCE_WORKER_ROOT="$RUN/science-worker"
# --- TTD_RECIPE=qubit-fix (user 2026-12-10, via blockana): Inkling qubit routing = the Inkling production recipe of
# circuit-fix (fixed 22,000 thinking + 10,000 answer in 65,536, length rule, cut-offs trained as reward 0, same advantage
# estimator) on the routing TASK, graded with the per-case contract parallel-v3 (4x4 trials, one farm request per routing
# case, recombined client-side by tpu.science.routing_parallel.aggregate). The task prompt / seed pool are the Gemma/Qwen
# qubit seeds' (QUBIT_ENV_FILE, sourced last for the TASK keys only). Refuses a code tree without parallel-v3.
elif [[ "${TTD_RECIPE:-}" == qubit-fix ]]; then
  grep -q "parallel-v3" "$WT/tpu/science/training_env.py" \
    || { echo "refused: $WT/tpu/science/training_env.py has no parallel-v3 routing contract"; exit 2; }
  export TTD_ENV=science_routing TTD_PROBLEM_TYPE=routing
  export SCIENCE_ROUTING_EVALUATOR=parallel-v3 SCIENCE_ROUTING_SUITE=full
  export CONTEXT_WINDOW=65536 TTD_M0_CONTEXT_WINDOW=65536 TTD_M0_TRAIN_MAX_SEQ=65536 TTD_M0_PHASE1_MAX_TOKENS=65536
  export TTD_FIXED_THINK_TOKENS=22000 TTD_FIXED_TOTAL_TOKENS=32000 TTD_FIXED_BUDGET_FIT=1 TTD_REJECT_TRUNCATED=0
  export TTD_PROMPT_EXTRA_RULE="${TTD_PROMPT_EXTRA_RULE:-Answer length: your final program must be at most ~600 lines (about 7,500 tokens); a longer answer is cut off and scores nothing.}"
  # ScienceTrainingReward requires NUM_CPUS_PER_TASK=4 + the local eval backend; grading itself runs on the farms.
  export TTD_EVAL_BACKEND=local EVAL_TIMEOUT=172800 NUM_CPUS_PER_TASK=4 TTD_ELITE_SLOTS=0 TTD_MIN_VALID_PER_GROUP=0
  unset TTD_ERDOS_RECORD TTD_ERDOS_CVXPY_SOLVERS TTD_GRADE_SEED TTD_GRADE_BUDGET_S TTD_INIT_STATE_SEED TTD_ERDOS_PROMPT
  if [ -n "${QUBIT_ENV_FILE:-}" ]; then
    [ -f "$QUBIT_ENV_FILE" ] || { echo "refused: QUBIT_ENV_FILE=$QUBIT_ENV_FILE missing"; exit 2; }
    # Task keys only (SCIENCE_ROUTING_* / TTD_INIT_STATE* / SKYRL_GRADING_FAMILIES): Inkling keeps its own model settings.
    bad=$(grep -vE '^\s*(#|$)|^(export )?(SCIENCE_ROUTING_[A-Z_]+|TTD_INIT_STATE[A-Z_]*|SKYRL_GRADING_FAMILIES)=' "$QUBIT_ENV_FILE" || true)
    [ -z "$bad" ] || { echo "refused: QUBIT_ENV_FILE sets non-task keys: $(echo "$bad" | head -3)"; exit 2; }
    set -a; . "$QUBIT_ENV_FILE"; set +a
  fi
  [[ "$GRADE_FARMS" == qubit ]] || { echo "refused: qubit-fix grades on GRADE_FARMS=qubit"; exit 2; }
  [[ "${TTD_MODEL:-}" == mini ]] || { echo "refused: qubit-fix runs the free Inkling-2-Mini (TTD_MODEL=mini)"; exit 2; }
  export WANDB_PROJECT=tinker-inkling-qubit
  [[ "$SCIENCE_ROUTING_EVALUATOR" == parallel-v3 ]] || { echo "refused: qubit-fix grades with parallel-v3 only"; exit 2; }
  # The launcher's default family is math; the env file must replace it with the farms' routing box.
  python3 -c 'import json,os,sys; f=json.loads(os.environ["SKYRL_GRADING_FAMILIES"]); sys.exit(0 if set(f)=={"routing"} else 1)' \
    || { echo "refused: qubit-fix needs SKYRL_GRADING_FAMILIES = the routing box only, from QUBIT_ENV_FILE"; exit 2; }
  # No Ray, no trainer ingress (as circuit-fix): grades go through the open-grading transport to the registry farms.
  export SKYRL_GRADING_URL=http://127.0.0.1:9 SCIENCE_WORKER_ROOT="$RUN/science-worker"
  # Grading events to grading-events.jsonl only, not also to client.log (needs a tree with 32d8ff18; ignored before).
  export SKYRL_EVENTS_QUIET=1
# --- TTD_RECIPE=newenvs (envs, 2026-11-28; launch only on the user's go): Kakeya-128 / AHC024 phase 1. Inkling's own
# production settings come from the campaign registry (tpu/newenvs/registry.py run_client_env + grading routing), written
# per run to NEWENVS_ENV_FILE; it is sourced LAST so it wins over everything above. Only the Tinker/client mechanics above
# (pipelining, resume, diagnostics, model-spec guard) stay this launcher's.
elif [[ "${TTD_RECIPE:-}" == newenvs ]]; then
  [ -f "${NEWENVS_ENV_FILE:-}" ] || { echo "refused: NEWENVS_ENV_FILE=${NEWENVS_ENV_FILE:-} missing"; exit 2; }
  [[ "$GRADE_FARMS" == newenvs-* ]] || { echo "refused: newenvs runs grade on GRADE_FARMS=newenvs-kakeya|newenvs-ahc|newenvs-janestreet"; exit 2; }
  unset TTD_ERDOS_RECORD TTD_ERDOS_CVXPY_SOLVERS TTD_ERDOS_PROMPT TTD_ERDOS_ANSWER_RULES TTD_INIT_STATE_SEED \
        TTD_GRADE_SEED TTD_GRADE_BUDGET_S TTD_ERDOS_PROMPT_CPUS TTD_FCALGO_MAX_CASES
  export TTD_ELITE_SLOTS=0 TTD_CROSS_WEIGHT=0 TTD_RESTART_RATIO=0
  set -a
  # shellcheck disable=SC1090
  . "$NEWENVS_ENV_FILE"
  set +a
  if [[ "$TTD_ENV" == science_ahc ]]; then
    # As circuit-fix: no Ray, no trainer ingress -- a dead ingress URL makes tpu.science.training_env grade through the
    # open-grading transport (the registry farms). Not set by the env file, so setting it after the source is safe.
    export SKYRL_GRADING_URL=http://127.0.0.1:9 SCIENCE_WORKER_ROOT="$RUN/science-worker"
  fi
  # The env file must describe THIS run on THIS launcher's registry.
  [[ "$SKYRL_RUN_ID" == "$NAME" && "$NUM_EPOCHS" == "$STEPS" && "$TTD_M0_LORA_SEED" == "$LORA_SEED" ]] \
    || { echo "refused: env file is for $SKYRL_RUN_ID / $NUM_EPOCHS steps / seed $TTD_M0_LORA_SEED, not $NAME $STEPS $LORA_SEED"; exit 2; }
  [[ "$SKYRL_GRADING_REGISTRY" == "$REG" ]] || { echo "refused: env registry $SKYRL_GRADING_REGISTRY != $REG"; exit 2; }
  [[ "$TTD_ENSEMBLE_MODELS" == "thinkingmachines/Inkling-2-Mini:peft:65536:free|"* ]] || { echo "refused: not the free Mini"; exit 2; }
  export TTD_RUN_DIR="$RUN" EXPERIMENT_NAME="$NAME" WANDB_PROJECT=tinker-inkling-newenvs
elif [[ -n "${TTD_RECIPE:-}" ]]; then
  echo "refused: unknown TTD_RECIPE=$TTD_RECIPE"; exit 2
fi
export SKYRL_GRADING_MAX_INFRA_RETRIES=8 SKYRL_GRADING_LONG_POLL_SECONDS=20
export SKYRL_GRADING_JOURNAL="$RUN/grading-journal.jsonl" SKYRL_GRADING_EVENTS="$RUN/grading-events.jsonl"

env | grep -E '^(TTD_|GROUP|NUM_|LEARNING|LORA|CONTEXT|EVAL|SKYRL_|KL_|KAKEYA_|SCIENCE_|JANESTREET_)' | sort > "$RUN/env.txt"
echo "TINKER_KEY_NAME=${TINKER_KEY:-1}" >> "$RUN/env.txt"   # which org trains/samples this run (name only, never the key)
echo "CODE_SKYRL=$(readlink -f "$WT")" >> "$RUN/env.txt"; echo "CODE_DISCOVER=$(readlink -f "$DISC")" >> "$RUN/env.txt"
echo "run $NAME steps $STEPS lora_seed $LORA_SEED grade_seed ${TTD_GRADE_SEED:-none (plain run())} -> $RUN"
if [[ "${LAUNCH_DRY:-0}" == 1 ]]; then echo "[launch_run] LAUNCH_DRY=1: env written to $RUN/env.txt; client not started"; exit 0; fi
cd "$WT"
# Diagnostics: tracebacks on native crashes / fatal signals, unbuffered output, and the exit status recorded.
export PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1
export DIAG_DIR="$RUN/diag"; mkdir -p "$DIAG_DIR"
set +e
# Forensics wrapper (same client; logs signals, kills, exits, heartbeats to $DIAG_DIR).
"$PY" -X faulthandler -W ignore::DeprecationWarning "$LDIR/diag_run.py" &
PID=$!
echo "[launch_run] client pid $PID (pgid $(ps -o pgid= -p $PID | tr -d ' '), sid $(ps -o sid= -p $PID | tr -d ' '))"
# strace: every signal delivered to any thread (with sender pid/uid for catchable ones) and how the process ends.
# Opt-in since 2026-11-28: strace -f slows every syscall of the traced client and cost ~18% CPU per run inside
# della-vis1's 7-CPU user cgroup (58% of periods throttled) while the clients' Tinker heartbeats were timing out.
SPID=""
if [[ "${LAUNCH_STRACE:-0}" == 1 ]]; then
  strace -f -qq -e trace=none -e signal=all -o "$DIAG_DIR/strace.log" -p "$PID" 2>"$DIAG_DIR/strace.err" &
  SPID=$!
fi
# Outside view every 10 s: state, rss, threads; records the last time the process was seen alive.
( while kill -0 "$PID" 2>/dev/null; do
    echo "$(date -u +%FT%TZ) $(ps -o stat=,etime=,rss=,nlwp= -p "$PID" 2>/dev/null)" >> "$DIAG_DIR/ps.log"; sleep 10
  done; echo "$(date -u +%FT%TZ) gone" >> "$DIAG_DIR/ps.log" ) &
wait "$PID"
rc=$?
echo "[launch_run] client exited rc=$rc at $(date -u +%FT%TZ) (128+N = killed by signal N)"
sleep 2; [[ -n "$SPID" ]] && kill "$SPID" 2>/dev/null
exit $rc
}
