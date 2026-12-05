"""Hardware gate 1 for MOMO v7nw: the per-adapter hot swap of a MODEL-level ingress on real farms.

    python -m tpu.momo.canary.canary_hotswap --ingress-url http://127.0.0.1:PORT \
        --adapter NAME1=TAR1 --adapter NAME2=TAR2 --adapter NAME3=TAR3 --replacement NEW_TAR3 \
        [--prompt-file ids.json] [--n 32] [--long-max-tokens 8192] [--short-max-tokens 64] [--out summary.json]

The ingress is a model ingress from the v7nw package (local_notrain --driver ingress --adapter-tars TAR1 TAR2 TAR3),
used by NOTHING else (the swap is real: afterwards it serves NEW_TAR3 in adapter 3's slot until it is restarted).
What it does, with tpu.momo.ingress.ModelIngressSession (the session MOMO-train uses) and the completion requests of
the frozen client (ttt_discover DirectBaseSamplingClient's payload, POST /v1/completions):

  1. opens the model's phase and starts one LONG group on adapter 1 and one on adapter 2;
  2. once both are on a farm, replaces adapter 3 (upload with previous_lora_name = adapter 3's committed name);
  3. sends a group naming the OLD adapter 3 (must be refused, 409), a short group on the NEW adapter 3 and a short
     group on adapter 1 (a new group of an untouched adapter);
  4. waits for everything and prints a JSON summary; exit code 1 if any check failed.

Checks (DEPLOY_V7NW.md section 6):
  hot_swap_advertised      /status of the ingress says adapter_hot_swap
  inflight_at_replace      both long groups were still running when the replace began (else the run proves nothing:
                           raise --long-max-tokens / --n)
  phase_kept               the ingress has the same phase after the replace; the replace answered as a hot swap
  long_groups_finished     both long groups returned 200 with n choices, none aborted
  old_name_refused         the group naming the old adapter 3 got 409
  new_name_served          the short group on the new adapter 3 returned 200
  new_set_on_farms         a leased farm was seen ready with exactly {adapter 1, adapter 2, NEW adapter 3}, and none
                           was seen ready with the old adapter 3 after the replace (ingress /status `leases`: what
                           each farm attested; a farm's own /status needs the lease token)
Timings (seconds from the start of the replace): replace_seconds (upload answered), pause_seconds (first farm ready
with the new set = first moment a NEW group of this model can be admitted), new_group_seconds / peer_group_seconds
(the short groups on the new adapter / on adapter 1 returned), long_group_seconds (each long group, from its start).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time

import httpx

from tpu.momo.ingress import ModelIngressSession, phase_prefix


def payload(model: str, prompt: list[int], n: int, max_tokens: int, temperature: float) -> dict:
    """The frozen client's request (ttt_discover.rl.ensemble.DirectBaseSamplingClient.request)."""
    return {'model': model, 'prompt': prompt, 'n': n, 'max_tokens': max_tokens, 'temperature': temperature,
            'top_p': 1.0, 'top_k': -1, 'logprobs': True, 'stream': False, 'return_token_ids': True}


async def complete(url: str, body: dict, timeout: float) -> dict:
    """One group, no retry: (status, seconds, choices, farms that served it, error text)."""
    t0 = time.monotonic()
    try:
        async with httpx.AsyncClient(timeout=timeout) as http:
            r = await http.post(url + '/v1/completions', json=body)
    except httpx.HTTPError as exc:
        return dict(status=None, seconds=round(time.monotonic() - t0, 2), error=f'{type(exc).__name__}: {exc}')
    out = dict(status=r.status_code, seconds=round(time.monotonic() - t0, 2))
    if r.status_code != 200:
        return dict(out, error=r.text[:300])
    choices = r.json().get('choices') or []
    served = sorted({json.dumps(c.get('served_by'), sort_keys=True) for c in choices if c.get('served_by')})
    return dict(out, choices=len(choices), finish=sorted({str(c.get('finish_reason')) for c in choices}),
                tokens=sum(len(c.get('token_ids') or []) for c in choices), served_by=[json.loads(s) for s in served])


async def status(url: str) -> dict:
    async with httpx.AsyncClient(timeout=15.0) as http:
        r = await http.get(url + '/status')
        r.raise_for_status()
        return r.json()


def committed(st: dict) -> set[str]:
    return set(st.get('committed_adapters') or []) | ({st['committed']} if st.get('committed') else set())


def groups_on_farms(st: dict) -> int | None:
    """Groups running on leased farms as the ingress reports them, or None when its /status does not say."""
    leases = st.get('leases', (st.get('borrowing') or {}).get('leases'))
    if not isinstance(leases, list):
        return None
    return sum(int(lease.get('active') or 0) for lease in leases)


async def run(args) -> dict:
    url = args.ingress_url.rstrip('/')
    names = [a.split('=', 1)[0] for a in args.adapter]
    tars = dict(a.split('=', 1) for a in args.adapter)
    if len(tars) != 3:
        raise SystemExit('give exactly three --adapter NAME=TAR (distinct names)')
    target = args.replace or names[2]
    peers = [n for n in names if n != target]
    prompt = json.load(open(args.prompt_file)) if args.prompt_file else list(range(1000, 1000 + args.prompt_tokens))
    if not (isinstance(prompt, list) and prompt and all(isinstance(t, int) for t in prompt)):
        raise SystemExit('--prompt-file must hold a JSON list of token ids')
    checks: dict[str, bool] = {}
    out: dict = dict(ingress=url, target=target, checks=checks)
    session = ModelIngressSession(url, tars, prefix=phase_prefix('canary-hotswap', 'model:' + args.tag),
                                  expected_n=args.n, linger=5.0)
    lora = {n: session.adapters[n][0] for n in names}
    old = lora[target]
    out['adapters'] = dict(lora)
    st = await status(url)
    checks['hot_swap_advertised'] = st.get('adapter_hot_swap') is True
    out['committed_before'] = sorted(committed(st))
    if not checks['hot_swap_advertised'] or not set(lora.values()) <= committed(st):
        out['error'] = ('the ingress does not advertise adapter_hot_swap (not a v7nw model ingress)'
                        if not checks['hot_swap_advertised'] else
                        'the ingress has not committed the three adapters given (wrong tars, or already swapped: '
                        'restart the ingress)')
        return out
    seen = dict(ready_new=None, ready_old_after=False, max_farms=0)

    async def watch(t0: float, want: set[str]):
        """Poll the ingress's lease view from the replace on (the leases are released once the groups are done)."""
        while True:
            try:
                leases = (await status(url)).get('leases') or []
            except (httpx.HTTPError, ValueError):
                leases = []
            seen['max_farms'] = max(seen['max_farms'], len(leases))
            for lease in leases:
                held = set(lease.get('adapters') or [])
                if lease.get('ready') and not lease.get('lost'):
                    if held == want and seen['ready_new'] is None:
                        seen['ready_new'] = round(time.monotonic() - t0, 2)
                    if old in held:
                        seen['ready_old_after'] = True
            await asyncio.sleep(args.poll)

    watcher = None
    try:
        async with session.job(peers[0]), session.job(peers[1]):
            phase = session.phase_id
            started = time.monotonic()
            longs = [asyncio.ensure_future(complete(url, payload(lora[p], prompt, args.n, args.long_max_tokens,
                                                                 args.temperature), args.timeout)) for p in peers]
            # both long groups on a farm (first lease: three uploads, maybe a compile) before the swap
            deadline = time.monotonic() + args.start_timeout
            while True:
                running = groups_on_farms(await status(url))
                if running is None:                    # an ingress that does not report it: wait a fixed time
                    await asyncio.sleep(args.settle)
                    break
                if running >= 2 or any(t.done() for t in longs) or time.monotonic() > deadline:
                    break
                await asyncio.sleep(args.poll)
            out['groups_on_farms_at_replace'] = running
            await asyncio.sleep(args.settle)
            checks['inflight_at_replace'] = not any(t.done() for t in longs) and running != 0
            t0 = time.monotonic()
            new = await session.replace(target, args.replacement)
            out['replace_seconds'] = round(time.monotonic() - t0, 2)
            out['new_lora'], out['old_lora'] = new, old
            watcher = asyncio.ensure_future(watch(t0, {lora[peers[0]], lora[peers[1]], new}))
            st = await status(url)
            now = committed(st)
            checks['phase_kept'] = ((st.get('borrowing') or {}).get('phase') == phase and new in now
                                    and old not in now and new != old and not st.get('updating'))
            out['committed_after'] = sorted(now)
            refused = await complete(url, payload(old, prompt, args.short_n, args.short_max_tokens, args.temperature),
                                     120.0)
            checks['old_name_refused'] = refused.get('status') == 409
            out['old_name_request'] = refused
            fresh, peer = await asyncio.gather(
                complete(url, payload(new, prompt, args.short_n, args.short_max_tokens, args.temperature),
                         args.timeout),
                complete(url, payload(lora[peers[0]], prompt[:-1] + [prompt[-1] + 1], args.short_n,
                                      args.short_max_tokens, args.temperature), args.timeout))
            out['new_group'], out['peer_group'] = fresh, peer
            out['new_group_seconds'] = out['peer_group_seconds'] = None
            checks['new_name_served'] = fresh.get('status') == 200 and fresh.get('choices') == args.short_n
            results = await asyncio.gather(*longs)
            out['long_groups'] = {p: r for p, r in zip(peers, results)}
            out['long_group_seconds'] = [round(r['seconds'], 1) for r in results]
            checks['long_groups_finished'] = all(
                r.get('status') == 200 and r.get('choices') == args.n and 'abort' not in (r.get('finish') or [])
                for r in results)
            out['seconds_long_groups_before_replace'] = round(t0 - started, 1)
            await asyncio.sleep(args.poll * 2)
    finally:
        if watcher is not None:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
        await session.aclose()
    # from the start of the replace (the short groups were sent right after it was answered and the 409 came back)
    base = out.get('replace_seconds', 0.0) + (out.get('old_name_request') or {}).get('seconds', 0.0)
    if out.get('new_group', {}).get('status') == 200:
        out['new_group_seconds'] = round(base + out['new_group']['seconds'], 2)
    if out.get('peer_group', {}).get('status') == 200:
        out['peer_group_seconds'] = round(base + out['peer_group']['seconds'], 2)
    out['pause_seconds'] = seen['ready_new']
    out['farms_seen'] = seen['max_farms']
    checks['new_set_on_farms'] = seen['ready_new'] is not None and not seen['ready_old_after']
    out['uploads'] = session.uploads
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ingress-url', required=True, help='the model ingress (v7nw package), used by nothing else')
    p.add_argument('--adapter', action='append', default=[], metavar='NAME=TAR',
                   help='three times: the tars the ingress was started with (--adapter-tars)')
    p.add_argument('--replacement', required=True, help='the new tar for the replaced adapter')
    p.add_argument('--replace', help='which adapter NAME is replaced (default: the third --adapter)')
    p.add_argument('--prompt-file', help='JSON list of token ids (a real AHC prompt); default: --prompt-tokens ids')
    p.add_argument('--prompt-tokens', type=int, default=512)
    p.add_argument('--n', type=int, default=32, help='samples of a long group (production: 32)')
    p.add_argument('--long-max-tokens', type=int, default=8192)
    p.add_argument('--short-n', type=int, default=2)
    p.add_argument('--short-max-tokens', type=int, default=64)
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--start-timeout', type=float, default=3600.0, help='wait for both long groups to reach a farm')
    p.add_argument('--settle', type=float, default=10.0, help='seconds the long groups run before the replace')
    p.add_argument('--poll', type=float, default=2.0)
    p.add_argument('--timeout', type=float, default=4 * 3600.0, help='per group')
    p.add_argument('--tag', default='canary')
    p.add_argument('--out', help='also write the summary here')
    args = p.parse_args(argv)
    try:
        summary = asyncio.run(run(args))
    except Exception as exc:  # noqa: BLE001  (a gate: every failure is a result)
        summary = dict(error=f'{type(exc).__name__}: {exc}', checks={})
    wanted = ('hot_swap_advertised', 'inflight_at_replace', 'phase_kept', 'long_groups_finished', 'old_name_refused',
              'new_name_served', 'new_set_on_farms')
    summary['passed'] = 'error' not in summary and all(summary['checks'].get(k) is True for k in wanted)
    summary['failed_checks'] = [k for k in wanted if summary['checks'].get(k) is not True]
    text = json.dumps(summary, indent=1, sort_keys=True)
    print(text)
    if args.out:
        with open(args.out, 'w') as f:
            f.write(text + '\n')
    return 0 if summary['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
