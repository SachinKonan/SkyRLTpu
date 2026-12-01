"""Archive many Tinker LoRA adapters to GCS (user 2026-11-30: archive every step adapter of finished runs before
pruning). For each input line "RUN STEP STATE_PATH": open a fresh ServiceClient (closed afterwards so its session ends
cleanly; Tinker allows load_state only as the FIRST call on a training client), create a training client from the
state, save_weights_external (HF format, 1 h TTL), stream each signed file URL into GCS_ROOT/RUN/STEP/<file>
(curl | gcloud storage cp -), check each GCS object's size against Content-Length, then delete the external copy
(free-tier keys cap checkpoint count). Skips steps already in GCS. One JSON line per checkpoint. Never deletes the
source checkpoint. usage: export_batch.py KEYNAME GCS_ROOT < list.txt      (key read from ~/.tinker_keys in-process)"""
import json, os, subprocess, sys, time
import tinker
k, root = sys.argv[1], sys.argv[2].rstrip('/')
KEY = open(os.path.expanduser(f'~/.tinker_keys/{k}')).read().strip()
items = [l.split() for l in sys.stdin if l.strip()]


def gsize(obj):
    p = subprocess.run(['gcloud', 'storage', 'ls', '-l', obj], capture_output=True, text=True)
    return int(p.stdout.split()[0]) if p.returncode == 0 and p.stdout.strip() else None


for run, step, state in items:
    # 2026-12-01 (Fable review): the destination names the state's session uuid, so "already in GCS" can only ever mean
    # THIS exact state was exported (a re-used run name or a re-done step gets its own folder). Older archives (before
    # this change) live at RUN/STEP and are tracked by their ledger rows' state paths.
    dest = f'{root}/{run}/{step}-{state.split("//")[1].split(":")[0][:8]}'
    out = dict(run=run, step=step, state=state, dest=dest, key=k)
    t0 = time.time()
    try:
        if gsize(f'{dest}/adapter_model.safetensors'):
            out.update(ok=True, skipped='already in GCS')
            print(json.dumps(out), flush=True)
            continue
        with tinker.ServiceClient(api_key=KEY) as sc:
            rc = sc.create_rest_client()
            tc = sc.create_training_client_from_state(state)
            ext = tc.save_weights_external(f'archive-{run[-24:]}-{step}-{int(time.time())}', ttl_seconds=3600).result()
            urls = rc.get_external_weights_urls(ext.path).result().urls
            total = 0
            for rel, url in sorted(urls.items()):
                obj = f'{dest}/{rel}'
                hdr = subprocess.run(['curl', '-sIL', url], capture_output=True, text=True).stdout.lower()
                size = int(hdr.rsplit('content-length:', 1)[-1].split()[0])
                p = subprocess.run(f'curl -sfL "$U" | gcloud storage cp - "{obj}" -q', shell=True,
                                   env=dict(os.environ, U=url), capture_output=True, text=True)
                if p.returncode:
                    raise RuntimeError(f'upload {rel}: {p.stderr[-200:]}')
                got = gsize(obj)
                if got != size:
                    raise RuntimeError(f'{rel}: GCS {got} != source {size}')
                total += size
            try:
                rc.delete_checkpoint_from_tinker_path(ext.path).result()
            except Exception as e:  # noqa: BLE001
                out['ext_delete_error'] = str(e)[:120]
        out.update(ok=True, files=sorted(urls), bytes=total)
    except Exception as e:  # noqa: BLE001
        out.update(ok=False, error=f'{type(e).__name__}: {str(e)[:250]}')
    out['s'] = round(time.time() - t0, 1)
    print(json.dumps(out), flush=True)
os._exit(0)
