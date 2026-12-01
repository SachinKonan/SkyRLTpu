"""Drive the dev failover shim on 127.0.0.1:8899: one /sample job (2 AHC s5 step-12 parents x 6 children), /status, then
/train update 1. Prints everything needed to check the failover. usage: test_failover_drive.py"""
import json, os, time, urllib.request
B = 'tinker://4dc3a520-3e4d-57f5-b043-ead9ca428985:train:0/sampler_weights/000012'
JOB = 'dev-failover-test:0:j00001'
d = json.load(open(os.path.expanduser('~/inkling-momo-dev/ahc024-s5-tree12.json')))
st = d.get('states') or []
st = list(st.values()) if isinstance(st, dict) else st
parents = sorted((s for s in st if isinstance(s, dict) and s.get('value') is not None), key=lambda s: -s['value'])[:2]


def post(path, body, timeout):
    req = urllib.request.Request(f'http://127.0.0.1:8899{path}', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    try:
        return json.load(urllib.request.urlopen(req, timeout=timeout))
    except urllib.error.HTTPError as e:
        return {'HTTP': e.code, 'body': e.read().decode()[:400]}


t = time.time()
r = post('/sample', dict(job_id=JOB, parent_states=parents, sampler_path=B, api_key='SHARDUL', n=6), 3600)
vals = [[c[1] for c in kids] for kids in r.get('children', [])] if 'children' in r else r
print(f'/sample in {time.time() - t:.0f}s: values {vals}', flush=True)
print('/status', json.load(urllib.request.urlopen('http://127.0.0.1:8899/status', timeout=30)), flush=True)
t = time.time()
r = post('/train', dict(adapter='dev-ahc', job_ids=[JOB], base_sampler_path=B, expected_update=1), 3600)
print(f'/train in {time.time() - t:.0f}s:', {k: r.get(k) for k in ('update', 'n_streamed_groups', 'n_datums', 'skipped',
      'state_path', 'sampler_path', 'seconds', 'HTTP', 'body', 'reason')}, flush=True)
os._exit(0)
