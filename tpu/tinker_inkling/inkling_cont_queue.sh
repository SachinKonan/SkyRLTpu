#!/usr/bin/env bash
# Serial Inkling frozen continuations to global step 36 (local NUM_EPOCHS 24) on key 2. User decision 2026-12-02 (via ana):
# keys stay as they are; continuations run one after another on key 2 (then 3 / KARTHU as AHC s5 / JS s2 finish);
# order mf9-s1 -> mf9-s2..s4 -> mcf-s1..s4 -> AHC g12-s1..s5. MOMO runs keep priority (they own their keys).
# A run is DONE when it has 24 trajectory files and its tinker-run-* unit is not active. The next run starts only after the
# previous one is done. A run that is not done and not active (crash / vis1 reboot) is relaunched: it resumes from its
# newest PUCT tree snapshot. Touch <run dir>/QUEUE_HOLD to hold a run (and everything after it).
# Only the Erdős mf9 runs are queued here: mcf (circuit) needs a circuit grading registry first, AHC g12 runs on w-3.
# Run on della-vis1: systemd-run --user --unit=tinker-cont-queue -p Restart=always -p RestartSec=60 /bin/bash -c "exec /bin/bash $O/inkling_cont_queue.sh >> $O/cont_queue.log 2>&1"
set -u
O=/scratch/gpfs/ZHUANGL/sk7524/tinker-inkling/ops
R=/scratch/gpfs/ZHUANGL/sk7524/tinker-inkling-runs
QUEUE=(${CONT_QUEUE:-mf9-s1 mf9-s2 mf9-s3 mf9-s4})
KEY=${CONT_KEY:-2}
# 12-03 paid-parallel lanes (user OK ~$400-450, circuit first): one queue unit per run, e.g.
#   CONT_QUEUE=mcf-s1 CONT_KEY=1 CONT_RECIPE_ARGS="TTD_RECIPE=circuit-fix GRADE_FARMS=inkc SKYRL_OPEN_GRADING_HTTP_CONCURRENCY=3 INKC_FARMS_JSON=..."
# The run's env.txt TTD_FROZEN_SAMPLER_PATH is the paid re-host of its own step-12 adapter (bit-identical, verified).
RECIPE_ARGS=(${CONT_RECIPE_ARGS:-TTD_RECIPE=tvg-fix GRADE_FARMS=v5p})
STEPS=24
log() { echo "$(date -u +%FT%TZ) $*"; }
ntraj() { ls "$R/$1"/tinker_log/*/member_*/trajectories 2>/dev/null | wc -l; }
active() { systemctl --user is-active -q "tinker-run-$1"; }
log "queue ${QUEUE[*]} on key $KEY (NUM_EPOCHS $STEPS)"
while true; do
  for run in "${QUEUE[@]}"; do
    if (( $(ntraj "$run") >= STEPS )) && ! active "$run"; then continue; fi       # done
    active "$run" && break                                                         # running: wait for it
    [[ -e "$R/$run/QUEUE_HOLD" ]] && { log "$run held (QUEUE_HOLD)"; break; }
    sp=$(grep -h '^TTD_FROZEN_SAMPLER_PATH=' "$R/$run/env.txt" | cut -d= -f2)
    [[ -n "$sp" ]] || { log "$run: no TTD_FROZEN_SAMPLER_PATH in env.txt; holding"; break; }
    [[ -e "$R/$run/env.txt.bak-13steps" ]] || cp -p "$R/$run/env.txt" "$R/$run/env.txt.bak-13steps"
    log "starting $run ($(ntraj "$run")/$STEPS steps) on key $KEY"
    systemctl --user reset-failed "tinker-run-$run" 2>/dev/null || true
    bash "$O/run_service.sh" run "$run" "$STEPS" "${run##*-s}" TTD_MODEL=mini "${RECIPE_ARGS[@]}" \
      LEARNING_RATE=0 KL_PENALTY_COEF=0 TTD_FROZEN_POLICY=1 TTD_FROZEN_SAMPLER_PATH="$sp" TINKER_KEY="$KEY"
    break
  done
  sleep 300
done
