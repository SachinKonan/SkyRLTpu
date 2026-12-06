"""Hardware gate 1 for MOMO v7nw / v8-mbb: the MAKE-BEFORE-BREAK per-adapter hot swap of a MODEL-level ingress on
real farms.

    python -m tpu.momo.canary.canary_hotswap --ingress-url http://127.0.0.1:PORT \
        --adapter NAME1=TAR1 --adapter NAME2=TAR2 --adapter NAME3=TAR3 --replacement NEW_TAR3 \
        [--prompt-file ids.json] [--n 32] [--long-max-tokens 8192] [--short-max-tokens 64] [--out summary.json]

The ingress is a model ingress with a spare LoRA slot (local_notrain --driver ingress --adapter-tars TAR1 TAR2 TAR3
--adapter-spare-slots 1; its farms: inference.max_loras 4, a bundle with capabilities.hot_swap), used by NOTHING else
(the swap is real: afterwards it serves NEW_TAR3 in adapter 3's place until it is restarted).
What it does, with tpu.momo.ingress.ModelIngressSession (the session MOMO-train uses) and the completion requests of
the frozen client (ttt_discover DirectBaseSamplingClient's payload, POST /v1/completions):

  1. opens the model's phase and starts one LONG group on adapter 1, one on adapter 2 and a shorter one
     (--old-max-tokens) on adapter 3's OLD version;
  2. once they are on farms, times a short group on adapter 1 (the baseline for a sibling group under this load);
  3. replaces adapter 3 (upload with previous_lora_name = adapter 3's committed name) and, at the same moment,
     sends short groups on adapter 1 and on adapter 2 (sibling groups DURING the swap);
  4. when the replace is answered: a group naming the OLD adapter 3 (must be refused, 409), a short group on the NEW
     adapter 3 and one more short group on adapter 1;
  5. waits for everything, watching the ingress's per-farm /status view, and prints a JSON summary; exit code 1 if
     any check failed.

Checks:
  make_before_break_advertised  /status of the ingress says adapter_hot_swap and adapter_spare_slots >= 1
  inflight_at_replace           the three long groups were still running when the replace began (else the run proves
                                nothing: raise --long-max-tokens / --old-max-tokens / --n)
  phase_kept                    the ingress has the same phase after the replace, the new name committed, not the old
  siblings_served_during_swap   the sibling groups sent WITH the replace returned 200
  sibling_pause_small           the slower of them took at most --max-sibling-pause seconds longer than the baseline
                                (sibling_pause_seconds: ~0 expected; the engines stop for the adapter load itself)
  no_farm_left_the_pool         from the replace until the new version was served, no leased farm was seen
                                'preparing' (the in-place swap's drain) and every farm seen had make_before_break
  old_name_refused              the NEW group naming the old adapter 3 got 409
  new_name_served               the short group on the new adapter 3 returned 200 (new_name_served_seconds: from the
                                start of the replace; new_name_on_farm_seconds: first farm seen holding it)
  old_group_finished            the group in flight on the OLD adapter 3 at the replace returned 200 with n choices
                                (not cancelled, not aborted): it finished on the old version
  old_name_drained_then_unloaded  the old name was seen loaded on a farm while that group ran (draining_adapters) and
                                on no farm after it finished (old_unloaded_seconds_after_group; the leases stay held by
                                the long groups of adapters 1 and 2)
  long_groups_finished          both long groups of adapters 1 and 2 returned 200 with n choices, none aborted
Timings are seconds from the start of the replace unless said otherwise: replace_seconds (upload answered = first farm
serves the new version), long_group_seconds (each long group, from its own start).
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


def leases_of(st: dict) -> list:
    leases = st.get('leases', (st.get('borrowing') or {}).get('leases'))
    return leases if isinstance(leases, list) else []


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
    variant = lambda k: prompt[:-1] + [prompt[-1] + k]       # distinct groups (the ingress keys a group by content)
    short = lambda model, k: complete(url, payload(model, variant(k), args.short_n, args.short_max_tokens,
                                                   args.temperature), args.timeout)
    checks: dict[str, bool] = {}
    out: dict = dict(ingress=url, target=target, checks=checks)
    session = ModelIngressSession(url, tars, prefix=phase_prefix('canary-hotswap', 'model:' + args.tag),
                                  expected_n=args.n, linger=5.0)
    lora = {n: session.adapters[n][0] for n in names}
    old = lora[target]
    out['adapters'] = dict(lora)
    st = await status(url)
    out['adapter_spare_slots'] = st.get('adapter_spare_slots')
    checks['make_before_break_advertised'] = (st.get('adapter_hot_swap') is True
                                              and int(st.get('adapter_spare_slots') or 0) >= 1)
    out['committed_before'] = sorted(committed(st))
    if not checks['make_before_break_advertised'] or not set(lora.values()) <= committed(st):
        out['error'] = ('the ingress does not advertise adapter_hot_swap with a spare LoRA slot (start it with '
                        '--adapter-spare-slots 1 on the v8-mbb package)'
                        if not checks['make_before_break_advertised'] else
                        'the ingress has not committed the three adapters given (wrong tars, or already swapped: '
                        'restart the ingress)')
        return out
    seen = dict(new_on_farm=None, old_draining=False, old_last_seen=None, preparing=0, not_mbb=0, not_ready=0,
                max_farms=0, polls=0)
    new_holder: list = [None]

    async def watch(t0: float):
        """Poll the ingress's per-farm view from the replace on."""
        while True:
            try:
                leases = leases_of(await status(url))
            except (httpx.HTTPError, ValueError):
                leases = None
            now = round(time.monotonic() - t0, 2)
            if leases is not None:
                seen['polls'] += 1
                seen['max_farms'] = max(seen['max_farms'], len(leases))
                new = new_holder[0]
                for lease in leases:
                    if lease.get('lost'):
                        continue
                    if seen['new_on_farm'] is None:          # until the new version is served somewhere
                        seen['preparing'] += bool(lease.get('preparing'))
                        seen['not_ready'] += not lease.get('ready')
                        seen['not_mbb'] += lease.get('make_before_break') is not True
                    if old in (lease.get('draining_adapters') or {}) or old in (lease.get('adapters') or []):
                        seen['old_draining'], seen['old_last_seen'] = True, now
                if new and seen['new_on_farm'] is None and any(
                        new in (lease.get('adapters') or []) and lease.get('ready') for lease in leases):
                    seen['new_on_farm'] = now
            await asyncio.sleep(args.poll)

    watcher = None
    try:
        async with session.job(peers[0]), session.job(peers[1]), session.job(target):
            phase = session.phase_id
            started = time.monotonic()
            longs = [asyncio.ensure_future(complete(url, payload(lora[p], prompt, args.n, args.long_max_tokens,
                                                                 args.temperature), args.timeout)) for p in peers]
            old_started = time.monotonic()
            old_group = asyncio.ensure_future(complete(
                url, payload(old, variant(7), args.n, args.old_max_tokens or max(1, args.long_max_tokens // 4),
                             args.temperature), args.timeout))
            inflight = longs + [old_group]
            # the three groups on farms (first lease: three uploads, maybe a compile) before the swap
            deadline = time.monotonic() + args.start_timeout
            while True:
                running = groups_on_farms(await status(url))
                if running is None:                    # an ingress that does not report it: wait a fixed time
                    await asyncio.sleep(args.settle)
                    break
                if running >= 3 or any(t.done() for t in inflight) or time.monotonic() > deadline:
                    break
                await asyncio.sleep(args.poll)
            out['groups_on_farms_at_replace'] = running
            await asyncio.sleep(args.settle)
            baseline = await short(lora[peers[0]], 1)
            out['baseline_sibling_group'] = baseline
            checks['inflight_at_replace'] = not any(t.done() for t in inflight) and running != 0
            t0 = time.monotonic()
            watcher = asyncio.ensure_future(watch(t0))
            # the replace and, at the same moment, sibling groups of both untouched adapters
            replacing = asyncio.ensure_future(session.replace(target, args.replacement))
            during = await asyncio.gather(short(lora[peers[0]], 2), short(lora[peers[1]], 3))
            out['sibling_groups_during_swap'] = during
            new = new_holder[0] = await replacing
            out['replace_seconds'] = round(time.monotonic() - t0, 2)
            out['new_lora'], out['old_lora'] = new, old
            st = await status(url)
            now = committed(st)
            checks['phase_kept'] = ((st.get('borrowing') or {}).get('phase') == phase and new in now
                                    and old not in now and new != old and not st.get('updating'))
            out['committed_after'] = sorted(now)
            out['leases_after_replace'] = leases_of(st)
            checks['siblings_served_during_swap'] = all(
                r.get('status') == 200 and r.get('choices') == args.short_n for r in during)
            if baseline.get('status') == 200 and checks['siblings_served_during_swap']:
                out['sibling_pause_seconds'] = round(max(r['seconds'] for r in during) - baseline['seconds'], 2)
                checks['sibling_pause_small'] = out['sibling_pause_seconds'] <= args.max_sibling_pause
            else:
                out['sibling_pause_seconds'], checks['sibling_pause_small'] = None, False
            t_after = time.monotonic()
            refused, fresh, peer = await asyncio.gather(
                complete(url, payload(old, variant(4), args.short_n, args.short_max_tokens, args.temperature), 120.0),
                short(new, 5), short(lora[peers[0]], 6))
            checks['old_name_refused'] = refused.get('status') == 409
            out['old_name_request'], out['new_group'], out['peer_group'] = refused, fresh, peer
            checks['new_name_served'] = fresh.get('status') == 200 and fresh.get('choices') == args.short_n
            if checks['new_name_served']:
                out['new_name_served_seconds'] = round(t_after - t0 + fresh['seconds'], 2)
            # the group in flight on the OLD version finishes on it; then every farm unloads the old name
            old_result = await old_group
            out['old_group'], out['old_group_seconds'] = old_result, round(time.monotonic() - old_started, 1)
            checks['old_group_finished'] = (old_result.get('status') == 200 and old_result.get('choices') == args.n
                                            and 'abort' not in (old_result.get('finish') or []))
            t_old_done = time.monotonic()
            while True:
                st = await status(url)
                listed = [l.get('url') for l in leases_of(st)
                          if old in (l.get('draining_adapters') or {}) or old in (l.get('adapters') or [])]
                if (not listed and old not in (st.get('adapter_draining') or {})) \
                        or time.monotonic() - t_old_done > args.unload_timeout:
                    break
                await asyncio.sleep(min(1.0, args.poll))
            out['old_still_loaded_on'], out['adapter_draining_after'] = listed, st.get('adapter_draining')
            out['old_unloaded_seconds_after_group'] = None if listed else round(time.monotonic() - t_old_done, 2)
            out['leases_after_unload'] = leases_of(st)
            out['siblings_running_at_unload'] = sum(1 for t in longs if not t.done())
            checks['old_name_drained_then_unloaded'] = (seen['old_draining'] and not listed
                                                        and old not in (st.get('adapter_draining') or {}))
            results = await asyncio.gather(*longs)
            out['long_groups'] = {p: r for p, r in zip(peers, results)}
            out['long_group_seconds'] = [round(r['seconds'], 1) for r in results]
            checks['long_groups_finished'] = all(
                r.get('status') == 200 and r.get('choices') == args.n and 'abort' not in (r.get('finish') or [])
                for r in results)
            out['seconds_long_groups_before_replace'] = round(t0 - started, 1)
    finally:
        if watcher is not None:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
        await session.aclose()
    out['new_name_on_farm_seconds'] = seen['new_on_farm']
    out['farms_seen'], out['status_polls'] = seen['max_farms'], seen['polls']
    out['farms_seen_preparing'], out['farms_seen_not_ready'] = seen['preparing'], seen['not_ready']
    checks['no_farm_left_the_pool'] = (seen['max_farms'] > 0 and seen['preparing'] == 0 and seen['not_mbb'] == 0
                                       and seen['new_on_farm'] is not None)
    out['uploads'] = session.uploads
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ingress-url', required=True, help='the model ingress (spare LoRA slot), used by nothing else')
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
    p.add_argument('--old-max-tokens', type=int, default=0,
                   help='max_tokens of the group in flight on the OLD version (default: --long-max-tokens / 4, so '
                        'it ends, and the old name is unloaded, while the other long groups still run)')
    p.add_argument('--max-sibling-pause', type=float, default=60.0,
                   help='most seconds a sibling group sent with the replace may take beyond the baseline group')
    p.add_argument('--unload-timeout', type=float, default=300.0,
                   help='how long after the old version\'s group ended its name may stay loaded on a farm')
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
    wanted = ('make_before_break_advertised', 'inflight_at_replace', 'phase_kept', 'siblings_served_during_swap',
              'sibling_pause_small', 'no_farm_left_the_pool', 'old_name_refused', 'new_name_served',
              'old_group_finished', 'old_name_drained_then_unloaded', 'long_groups_finished')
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
