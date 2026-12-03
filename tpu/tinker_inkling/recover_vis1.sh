#!/usr/bin/env bash
# Recreate the MOMO-era Inkling units on della-vis1 after a reboot (written 2026-11-27 when vis1 went down ~21:35Z).
# All of these were transient systemd-run units, so none survive a reboot. tinker-boot (resume-all) only restores the old
# tunnel_loop / tinker-watch / tinker-viz / unstopped grids. Run on della-vis1:  bash recover_vis1.sh
# Same settings as before the crash. The MOMO-train shim reuses its store (same --tag) and resumes from its ledger.
# The Inkling arm runs (mf9-s5, mcf-s5, mxe-*, mxc-*) had all finished, so none are restarted.
set -u
[[ $(hostname -s) == della-vis1* ]] || { echo "refusing: run this on della-vis1, not $(hostname -s)"; exit 2; }
O=/scratch/gpfs/ZHUANGL/sk7524/tinker-inkling/ops
PY=/scratch/gpfs/ZHUANGL/sk7524/tinker-inkling/venv/bin/python
R=/scratch/gpfs/ZHUANGL/sk7524/tinker-inkling-runs
MTRAIN_TAG="${MTRAIN_TAG:-circuit-b2-mtrain3}"  # fresh rerun (user via ana 2026-11-28); mtrain2 store kept

unit() {  # name, then the command (string); idempotent
  local u=$1; shift
  systemctl --user stop "$u" 2>/dev/null || true
  systemctl --user reset-failed "$u" 2>/dev/null || true
  systemd-run --user --unit="$u" --collect -p Restart=always -p RestartSec=30 -p StartLimitIntervalSec=0 /bin/bash -c "$*"
}

# 1. grading tunnels (sticky port maps portmap-27880/28000.json on GPFS keep every farm on its old port)
# 12-03: the 6utv/6iuv/eftt circuit farms have no external IP -> jump via OD w-3 (same 10.202 VPC)
JUMP_IP=173.255.121.170 bash "$O/run_service.sh" tunnel-inkc /scratch/gpfs/ZHUANGL/sk7524/rq4-local/tvg/inkling/ink-circuit-farms-plus.json
# jump = OD w-3 (same 10.202 VPC as the 6utv/eftt farms); 8.234.57.45 stopped answering 12-02 ~08Z (mf9-s1 grading no_pool 6 h)
bash "$O/run_service.sh" tunnel-v5p 173.255.121.170
# 2. watcher: registry sync (inkc + v6emath), stall watchdog incl. shim checks, prune, storage alert
unit tinker-fork-watch "exec /bin/bash $O/fork_watch.sh >> $O/fork_watch.log 2>&1"
# serial Inkling frozen continuations to global 36 on key 2 (user 12-02); relaunches a crashed/rebooted queue run itself
unit tinker-cont-queue "CONT_QUEUE='mf9-s1 mf9-s2' CONT_KEY=2 exec /bin/bash $O/inkling_cont_queue.sh >> $O/cont_queue.log 2>&1"
# 12-03 paid-parallel lanes on key 1 (user OK ~\$400-450): each run's env.txt samples its PAID re-host (bit-identical)
for r in mf9-s3 mf9-s4; do
  unit tinker-cont-queue-$r "CONT_QUEUE=$r CONT_KEY=1 exec /bin/bash $O/inkling_cont_queue.sh >> $O/cont_queue_$r.log 2>&1"
done
CIRC="TTD_RECIPE=circuit-fix GRADE_FARMS=inkc SKYRL_OPEN_GRADING_HTTP_CONCURRENCY=3 INKC_FARMS_JSON=/scratch/gpfs/ZHUANGL/sk7524/rq4-local/tvg/inkling/ink-circuit-farms-plus.json"
for r in mcf-s1 mcf-s2 mcf-s3 mcf-s4; do
  unit tinker-cont-queue-$r "CONT_QUEUE=$r CONT_KEY=1 CONT_RECIPE_ARGS='$CIRC' exec /bin/bash $O/inkling_cont_queue.sh >> $O/cont_queue_$r.log 2>&1"
done
# 3. frozen MOMO shims
unit tinker-shim-erdos "exec $PY -u $O/inkling_sample.py serve erdos 18790 $R/mf9-s1/env.txt SKYRL_GRADING_REGISTRY=$O/registry-v5p.json SKYRL_OPEN_GRADING_K=64 SKYRL_OPEN_GRADING_HTTP_CONCURRENCY=8 >> $O/shim_erdos.log 2>&1"
unit tinker-shim-circuit "exec $PY -u $O/inkling_sample.py serve circuit 18791 >> $O/shim_circuit.log 2>&1"
# 4. MOMO-train shim (same store -> resumes its ledger; publish on per the user's decision)
# MOVED to eftt h30 (inkling-momo-train-circuit, 2026-11-28 22:32Z) -- NEVER start on vis1 (would fork the store): unit tinker-shim-momo-train "exec $PY -u $O/inkling_momo_train_stream.py serve circuit 18793 --env-txt $R/mc-s5/env.txt --state tinker://b9352b42-346c-5f14-bafc-662d0219e950:train:0/weights/000012 --base-sampler tinker://b9352b42-346c-5f14-bafc-662d0219e950:train:0/sampler_weights/000012 --key HARISH --tag $MTRAIN_TAG --adapter-name circuit-inkling-s5-a12 --publish >> $O/shim_momo_train.log 2>&1"

# 5. Erdős MOMO-train shim (user 2026-11-28): mn9-s5 recipe, graded on the slim v6e math pool (registry-v5p = farms-v6emath)
MTRAIN_ERDOS_TAG="${MTRAIN_ERDOS_TAG:-erdos-b2-mtrain3}"  # fresh rerun; mtrain2 store kept
C=/scratch/gpfs/ZHUANGL/sk7524/tinker-inkling/code
# MOVED to eftt h31 (inkling-momo-train-erdos, 2026-11-28 22:32Z) -- NEVER start on vis1: unit tinker-shim-momo-train-erdos "exec $PY -u $O/inkling_momo_train_stream.py serve erdos 18795 --env-txt $R/mn9-s5/env.txt --state tinker://307a1783-ac19-5274-941a-308a43108638:train:0/weights/000012 --base-sampler tinker://307a1783-ac19-5274-941a-308a43108638:train:0/sampler_weights/000012 --key 1 --tag $MTRAIN_ERDOS_TAG --adapter-name erdos-inkling-s5-a12 --publish --set CODE_SKYRL=$C/skyrl-28b4c4aa866a-tfsci --set CODE_DISCOVER=$C/discover-0766e2413eb0 --set SKYRL_GRADING_REGISTRY=$O/registry-v5p.json --set SKYRL_GRADER_HASH_FILES=__init__.py,cgroup_limits.py,core_pool.py,cpu_slots.py,farm_resources.py,grading_dedup.py,grading_transport.py,math_grade.py,math_runner.py,placement_resources.py,placement_runtime.py,rewards.py,routing_resources.py,unit.py,worker.py --set SKYRL_OPEN_GRADING_K=64 --set SKYRL_OPEN_GRADING_HTTP_CONCURRENCY=8 >> $O/shim_momo_train_erdos.log 2>&1"

sleep 40
for p in 18790 18791; do
  printf '%s: ' "$p"; curl -s -m 20 -X POST -H 'Content-Type: application/json' -d '{}' "http://127.0.0.1:$p/sample"; echo
done
printf '18793: '; curl -s -m 20 http://127.0.0.1:18793/status; echo
printf '18795: '; curl -s -m 20 http://127.0.0.1:18795/status; echo
for u in tinker-tunnel-inkc tinker-tunnel-v5p tinker-fork-watch tinker-shim-erdos tinker-shim-circuit tinker-shim-momo-train tinker-shim-momo-train-erdos; do
  echo "$u $(systemctl --user is-active "$u")"
done
