#!/usr/bin/env bash
# Standing checkpoint policy (user 2026-12-01): every Inkling run keeps steps 1/12/25 + 'final' + its newest step on Tinker;
# every other step's adapter goes to GCS, then fork_watch's prune_below deletes it from Tinker (it deletes only steps with
# an ok row in adapter_archive.jsonl). This loop does the GCS half every 2 h: list (archive_list.py) -> on w-3 publish
# each path with its owner key (publish_owned.py) and export via JON (export_batch.py, size-checked) -> append the result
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
    && ssh "${S[@]}" "gcpuser@$W3" "cd ~/inkling-runs && ./venv/bin/python -W ignore /tmp/publish_owned.py < /tmp/archive_cycle.list 2>&1 | grep -v -E 'INFO|WARN' | grep -v '^published' ; timeout 14400 ./venv/bin/python -W ignore ops/export_batch.py JON $GCS < /tmp/archive_cycle.list > ops/archive_cycle_$ts.out 2> ops/archive_cycle_$ts.err; cat ops/archive_cycle_$ts.out" > "$O/archive_cycle_$ts.out"
    ok=$(grep -c '"ok": true' "$O/archive_cycle_$ts.out")
    grep '^{' "$O/archive_cycle_$ts.out" >> "$R/adapter_archive.jsonl"
    echo "$(date -u +%FT%TZ) cycle $ts: exported ok $ok of $n (fork_watch prune deletes them within ~30 min)"
    grep '"ok": false' "$O/archive_cycle_$ts.out" | head -3 | cut -c1-250
  fi
  sleep 7200
done
