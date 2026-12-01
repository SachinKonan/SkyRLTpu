# ON w-3, dev dir only: start a dev MOMO-train shim on 8899 whose initial key (TAI) is forced to stall
# (INKLING_DEBUG_STALL_KEY; the stall happens BEFORE any Tinker call, so TAI is never contacted), drive one job + /train,
# then show the failover evidence. Dev store/claims/inflight dirs are separate from the live shims'.
set -u
cd ~/inkling-momo-dev
rm -rf momo_train/dev-failover-test /dev/shm/inkling-dev-claims /dev/shm/inkling-dev-inflight
mkdir -p momo_train
python3 - <<'EOF'
import json
d = json.load(open('/home/gcpuser/inkling-momo/ops/published_adapters-ahc-gen-b1.json'))
json.dump({'keys': ['SHARDUL', 'LINRONG'], 'paths': d['paths'], 'note_keys': 'DEV failover test'},
          open('/home/gcpuser/inkling-momo-dev/published_dev.json', 'w'), indent=1)
EOF
R=/home/gcpuser/inkling-runs; U=tinker://4dc3a520-3e4d-57f5-b043-ead9ca428985:train:0
env INKLING_MOMO_TRAIN_STORE=$HOME/inkling-momo-dev/momo_train INKLING_PUBLISHED_ADAPTERS=$HOME/inkling-momo-dev/published_dev.json \
  INKLING_TRAIN_STALL_S=240 INKLING_DEBUG_STALL_KEY=TAI INKLING_TRAIN_POOL=SHARDUL,LINRONG \
  INKLING_TRAIN_CLAIM_DIR=/dev/shm/inkling-dev-claims INKLING_INFLIGHT_DIR=/dev/shm/inkling-dev-inflight \
  HF_HOME=$HOME/inkling-momo/hf PYTHONUNBUFFERED=1 \
  nohup ../inkling-momo/venv/bin/python -u -W ignore inkling_momo_train_stream.py serve ahc 8899 \
  --env-txt $HOME/inkling-momo-dev/ahc024-s5.env.txt --state $U/weights/000012 --base-sampler $U/sampler_weights/000012 \
  --key TAI --tag dev-failover-test --adapter-name dev-ahc \
  --set CODE_SKYRL=$R/code/SkyRL-newenvs-phase1-f408a6e8 --set CODE_DISCOVER=$R/code/SkyRL-newenvs-phase1-f408a6e8/third_party/discover \
  --set SKYRL_GRADING_REGISTRY=$R/run/registry-newenvs-ahc.json > dev_shim.log 2>&1 &
DEVPID=$!; echo "dev shim pid $DEVPID"
for i in $(seq 1 30); do sleep 5; curl -s -m 5 127.0.0.1:8899/status > /dev/null && break; done
ls -la /dev/shm/inkling-dev-claims/
timeout 3600 ../inkling-momo/venv/bin/python -u -W ignore test_failover_drive.py 2>&1 | grep -vE "INFO|WARN"
echo "--- shim log (failover lines)"; grep -E "FAILOVER|stalled|resumed|rebuilt|/train|meta.json key|failed" dev_shim.log | cut -c1-260
echo "--- meta"; python3 -c "import json;m=json.load(open('momo_train/dev-failover-test/meta.json'));print(m['key'], m.get('key_history'))"
echo "--- ledger"; cat momo_train/dev-failover-test/updates.jsonl | cut -c1-300
echo "--- claims"; for f in /dev/shm/inkling-dev-claims/*; do echo "$(basename $f) $(cat $f)"; done

echo "--- stopping dev shim $DEVPID"; kill $DEVPID 2>/dev/null
