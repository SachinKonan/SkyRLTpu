"""Run an Inkling newenvs client on an eftt host: env from the JSON config, the Tinker key read from
~/.tinker_keys/<KEY> into this process only (never in the unit env, argv or logs), then the pinned client entrypoint.
usage: host_client.py CONFIG.json"""
import json, os, runpy, sys
cfg = json.load(open(sys.argv[1]))
os.environ.update(cfg['env'])
with open(os.path.expanduser(f"~/.tinker_keys/{cfg['key']}")) as fh:
    os.environ['TINKER_API_KEY'] = fh.read().strip()
code = cfg['code']
disc = f'{code}/third_party/discover'
os.environ['PYTHONPATH'] = f'{disc}:{code}:{code}/tpu'
sys.path[:0] = [disc, code, f'{code}/tpu']
os.makedirs(cfg['env']['DIAG_DIR'], exist_ok=True)
# Tokenizer self-check (2026-11-29): refuse to run with a tokenizer that does not encode like della's (see
# inkling_sample.check_tokenizer; the fresh-venv tinker_cookbook backport trap).
import hashlib
from ttt_discover.tinker_utils.misc_utils import get_tokenizer
_probe = 'You are an expert in harmonic analysis, numerical optimization, and mathematical discovery. Erdős C₅ ≤ 0.38'
_sha = hashlib.sha1(json.dumps(get_tokenizer('thinkingmachines/Inkling-2-Mini').encode(_probe)).encode()).hexdigest()[:12]
if 'Inkling-2-Mini' in os.environ.get('TTD_ENSEMBLE_MODELS', '') and _sha != 'd4eb37665660':
    raise SystemExit(f'REFUSING TO RUN: Inkling-2-Mini tokenizer probe {_sha} != d4eb37665660 (della)')
print(f'[host_client] tokenizer self-check ok {_sha}', flush=True)
os.chdir(code)
print(f"[host_client] {cfg['name']} key {cfg['key']} code {code}", flush=True)
sys.argv = ['tpu/run_ttd_ensemble.py']
runpy.run_path('tpu/run_ttd_ensemble.py', run_name='__main__')
