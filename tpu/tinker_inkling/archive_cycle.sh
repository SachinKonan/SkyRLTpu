#!/usr/bin/env bash
# Standing checkpoint policy (user 2026-12-01): every Inkling run keeps steps 1/12/25 + 'final' + its newest step on Tinker;
# every other step's adapter goes to GCS, then fork_watch's prune_below deletes it from Tinker (it deletes only steps with
# an ok row in adapter_archive.jsonl). This loop does the GCS half every 2 h: list (archive_list.py) -> on w-3 publish
# each path with its owner key (publish_owned.py) and export via TONY (12-01: exports open a TRAINING client, so they run only on a key with no trainer and none planned; TONY since 13:3xZ, when AHC b1 moved to TAI) (export_batch.py, size-checked) -> append the result
# rows to the ledger. Runs on della-vis2 as unit tinker-archive-cycle.
set -u
O=/scratch/gpfs/ZHUANGL/sk7524/tinker-inkling/ops
R=/scratch/gpfs/ZHUANGL/sk7524/tinker-inkling-runs
W3=173.255.121.170
K=/scratch/gpfs/ZHUANGL/sk7524/tpuswarm-state/sky-home-v6e32/.sky/clients/7bfcb694/ssh/sky-key
S=(-i "$K" -o BatchMode=yes -o IdentitiesOnly=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=60)
GCS=gs://sk7524-tinker-tpu-us-central2/tinker-adapter-archive
while true; do
  ts=$(date -u +%Y%m%dT%H%MZ)
  python3 "$O/archive_list.py" > "$O/archive_cycle.list" 2> "$O/archive_cycle.list.err"
  n=$(wc -l < "$O/archive_cycle.list")
  echo "$(date -u +%FT%TZ) cycle $ts: $n to archive ($(cat "$O/archive_cycle.list.err"))"
  if (( n > 0 )); then
    scp -q "${S[@]}" "$O/archive_cycle.list" "$O/publish_owned.py" "gcpuser@$W3:/tmp/" \
    && ssh "${S[@]}" "gcpuser@$W3" "cd ~/inkling-runs && ./venv/bin/python -W ignore /tmp/publish_owned.py < /tmp/archive_cycle.list 2>&1 | grep -v -E 'INFO|WARN' | grep -v '^published' ; timeout 14400 ./venv/bin/python -W ignore ops/export_batch.py ${EXPORT_KEY:-TONY} $GCS < /tmp/archive_cycle.list > ops/archive_cycle_$ts.out 2> ops/archive_cycle_$ts.err; cat ops/archive_cycle_$ts.out" > "$O/archive_cycle_$ts.out"
    ok=$(grep -c '"ok": true' "$O/archive_cycle_$ts.out")
    grep '^{' "$O/archive_cycle_$ts.out" >> "$R/adapter_archive.jsonl"
    echo "$(date -u +%FT%TZ) cycle $ts: exported ok $ok of $n (fork_watch prune deletes them within ~30 min)"
    grep '"ok": false' "$O/archive_cycle_$ts.out" | head -3 | cut -c1-250
  fi
  # MOMO-train stores on w-3 (user 2026-12-01 "offload older updates"): momo_offload.py picks updates that are not among
  # a store's newest two (nor started-from by a kept one) and whose update-two-later is > 4 h old; export via the same
  # key, then verify GCS size + delete (state + sampler, owner key) in one step on w-3. Sequential after the run exports
  # so only one export client is open at a time.
  # PAUSED 12-01 21:4xZ (step-20 plan item 0c): finished MOMO-train blocks get EXTENDED 78 -> 144, so every MOMO store's
  # Tinker checkpoints stay. Re-enable with MOMO_OFFLOAD=1 in the unit env.
  [[ "${MOMO_OFFLOAD:-0}" == 1 ]] && scp -q "${S[@]}" "$O/publish_owned.py" "gcpuser@$W3:/tmp/" && ssh "${S[@]}" "gcpuser@$W3" "cd ~/inkling-runs && \
    python3 ~/inkling-momo/ops/momo_offload.py list > /tmp/momo_list_$ts.txt && if [ -s /tmp/momo_list_$ts.txt ]; then \
    ./venv/bin/python -W ignore /tmp/publish_owned.py < /tmp/momo_list_$ts.txt > /dev/null 2>&1; \
    timeout 7200 ./venv/bin/python -W ignore ops/export_batch.py ${EXPORT_KEY:-TONY} ${GCS%/*}/tinker-momo-archive \
      < /tmp/momo_list_$ts.txt > /tmp/momo_export_$ts.out 2> /tmp/momo_export_$ts.err; \
    ./venv/bin/python -W ignore ~/inkling-momo/ops/momo_offload.py delete /tmp/momo_export_$ts.out 2>&1 | grep -vE 'INFO|WARN'; \
    else echo 'nothing to offload'; fi" 2>&1 | sed "s/^/$(date -u +%FT%TZ) momo $ts: /"
  # w-3 disk (97 GB root filled to 100% 12-01 12:10Z): move live MOMO stores' already-trained stream versions (older than
  # current update - 1) to GCS, verified, then delete locally. Plain file copies; no Tinker clients.
  ssh "${S[@]}" "gcpuser@$W3" "bash ~/inkling-momo/ops/archive_old_versions.sh" 2>&1 | grep -E "moved|MISMATCH|FAILED|/dev/root" \
    | sed "s/^/$(date -u +%FT%TZ) disk $ts: /"
  sleep 3600
done
