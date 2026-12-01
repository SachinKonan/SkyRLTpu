"""Publish each given checkpoint path with whichever of our keys owns it (so another key can export/sample it). Owner is
found by listing every key's checkpoints (keys from ~/.tinker_keys, read in-process). Reads 'RUN STEP PATH' lines (or
bare paths) on stdin; prints one line per path. usage: publish_owned.py < list.txt"""
import glob, os, sys
import tinker
paths = [l.split()[-1] for l in sys.stdin if l.strip()]
want = {p.split('//')[1].split(':')[0] for p in paths}
owner, rcs = {}, {}
for f in sorted(glob.glob(os.path.expanduser('~/.tinker_keys/*'))):
    k = os.path.basename(f)
    if not want - set(owner):
        break
    try:
        rc = tinker.ServiceClient(api_key=open(f).read().strip()).create_rest_client()
        off = 0
        while True:
            page = rc.list_user_checkpoints(limit=100, offset=off).result().checkpoints
            for c in page:
                u = c.tinker_path.split('//')[1].split(':')[0]
                if u in want:
                    owner.setdefault(u, k); rcs[k] = rc
            if len(page) < 100:
                break
            off += 100
    except Exception as e:  # noqa: BLE001
        print(f'key {k}: listing failed {type(e).__name__}', flush=True)
for p in paths:
    u = p.split('//')[1].split(':')[0]
    k = owner.get(u)
    if not k:
        print('NO OWNER', p, flush=True); continue
    try:
        rcs[k].publish_checkpoint_from_tinker_path(p).result(); print('published', p, 'owner', k, flush=True)
    except Exception as e:  # noqa: BLE001
        print('publish', p, 'owner', k, '->', type(e).__name__, str(e)[:100], flush=True)
