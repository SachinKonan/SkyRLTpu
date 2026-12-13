"""Aggregate-only feedback. No day index, no date and no day count ever reaches the candidate.

The reduced set agreed for launch: the headline against both references, the daily
spread, the drift by parameter group, and the resource line. The block/tercile/
channel/architecture tables of the full spec slot in beside these without changing
anything here.
"""
from __future__ import annotations
import numpy as np

BLOCK = 10
PAIRED_BLOCK = 5      # day-block length of the candidate-vs-baseline s.e. (100-day episodes)


def _r2(sse, energy, index=None):
    s = np.asarray(sse, float); e = np.asarray(energy, float)
    if index is not None:
        s = s[index]; e = e[index]
    total = e.sum()
    return 1 - s.sum() / total if total else float('nan')


def paired_se_vs_baseline(record, calibration, draws=1000, block=PAIRED_BLOCK):
    """Day-sampling s.e. of (this rule's R^2 - the baseline rule's R^2) on the same days.

    Paired: both rules are resampled on the same day blocks, so what is left is the noise
    of the difference itself. It differs from rule to rule (a rule close to the baseline
    has a small one), which is why it is computed per grade and not stored as one number.
    None when the calibration carries no per-day baseline terms.
    """
    b_sse = (calibration or {}).get('base_day_sse'); b_energy = (calibration or {}).get('base_day_energy')
    daily = record.get('daily') or []
    if not b_sse or not b_energy or len(b_sse) != len(daily):
        return None
    return block_bootstrap_se([d['sse'] for d in daily], [d['energy'] for d in daily],
                              b_sse, b_energy, draws=draws, block=block)


def block_bootstrap_se(a_sse, a_energy, b_sse=None, b_energy=None,
                       draws=2000, block=BLOCK, seed=0):
    """Day-sampling s.e. of an R^2, or of a paired difference, over day blocks."""
    a_sse = np.asarray(a_sse, float); a_energy = np.asarray(a_energy, float)
    if b_sse is not None:
        b_sse = np.asarray(b_sse, float); b_energy = np.asarray(b_energy, float)
    n = len(a_sse)
    starts = np.arange(0, n, block)
    rng = np.random.default_rng(seed)
    values = np.empty(draws)
    for d in range(draws):
        pick = rng.integers(0, len(starts), len(starts))
        index = np.concatenate([np.arange(starts[p], min(starts[p] + block, n))
                                for p in pick])
        value = _r2(a_sse, a_energy, index)
        if b_sse is not None:
            value -= _r2(b_sse, b_energy, index)
        values[d] = value
    return float(values.std(ddof=1))


def render(record, calibration=None, pass_cap=4.0, memory_ratio=None):
    if record['status'] != 'ok':
        f = record.get('failure') or {}
        lines = ['=== Evaluator feedback ===',
                 f"status: {record['status']} | reward 0 | weighted R^2 n/a"
                 + (f" (baseline {calibration['r2_base']:.5f})" if calibration else ''),
                 f"verdict: {f.get('message', 'the run failed')}"]
        if f.get('where'):
            lines.append(f"where: {f['where']}")
        if f.get('hint'):
            lines.append(f"fix hint: {f['hint']}")
        lines.append('=== end feedback ===')
        return '\n'.join(lines)

    sse = [d['sse'] for d in record['daily']]
    energy = [d['energy'] for d in record['daily']]
    day_r2 = np.array([d['weighted_r2'] for d in record['daily']], float)
    r2 = record['weighted_r2']
    out = ['=== Evaluator feedback ===']
    head = f"weighted R^2 {r2:.5f}"
    verdict = 'valid'
    if calibration:
        base = calibration['r2_base']; noadapt = calibration['r2_noadapt']
        reward = record.get('reward')
        out.append(f"status: ok | reward {reward:.4f} | {head} "
                   f"(baseline {base:.5f}, no-adapt {noadapt:.5f})")
        se = record.get('paired_se')
        delta = r2 - base
        verdict = f"valid; {delta:+.5f} R^2 over baseline"
        if se:
            call = ('a tie with the baseline' if abs(delta) < se else
                    'better than the baseline' if delta > 0 else 'worse than the baseline')
            verdict += (f" (s.e. of this difference {se:.5f}, paired day-block bootstrap: "
                        f"{delta / se:+.1f} s.e., {call})")
    else:
        out.append(f"status: ok | {head}")
    passes = record.get('passes', {})
    mean_passes = max((v['mean'] for v in passes.values()), default=0.)
    max_passes = max((v['max'] for v in passes.values()), default=0.)
    out.append(f"verdict: {verdict}; {mean_passes:.2f} passes/network-morning "
               f"(limit {pass_cap})")
    out.append('')
    out.append('[1] Overall: 6-network average, channel 0')
    out.append('rule       R^2       vs no-adapt  vs baseline  days beating no-adapt  '
               'median day  10th-pct day')

    def row(name, value, days_beating, median, p10):
        vs_na = f"{value - calibration['r2_noadapt']:+.5f}" if calibration else '      -'
        vs_b = f"{value - calibration['r2_base']:+.5f}" if calibration else '      -'
        # A share, never a count: the number of days is not shown to the rule's author.
        beat = f"{days_beating / record['days']:.0%}" if days_beating is not None else '    -'
        return (f"{name:<10} {value:8.5f}  {vs_na:>11}  {vs_b:>11}  {beat:>21}  "
                f"{median:10.4f}  {p10:12.4f}")

    beating = None
    if calibration and calibration.get('noadapt_day_r2'):
        na = np.array(calibration['noadapt_day_r2'], float)[:len(day_r2)]
        beating = int((day_r2 > na).sum())
    out.append(row('yours', r2, beating, float(np.median(day_r2)),
                   float(np.quantile(day_r2, 0.1))))
    if calibration:
        for name, key in (('baseline', 'base'), ('no-adapt', 'noadapt')):
            days = calibration.get(f'{key}_day_r2')
            if not days:
                continue
            d = np.array(days, float)
            b = None
            if key == 'base' and calibration.get('noadapt_day_r2'):
                b = int((d > np.array(calibration['noadapt_day_r2'], float)).sum())
            out.append(row(name, calibration[f'r2_{key}'], b,
                           float(np.median(d)), float(np.quantile(d, 0.1))))
    out.append('')
    drift = record.get('drift') or {}
    if drift:
        out.append('[6] Drift at end of window, ||theta-theta0||/||theta0||')
        out.append('group   GRU-A    GRU-B')
        for group in ('gru', 'heads', 'out'):
            a = drift.get('stacked', {}).get(group, 0.)
            b = drift.get('dense', {}).get(group, 0.)
            out.append(f"{group:<7} {a:.4f}   {b:.4f}")
        out.append('')
    tools_s = record.get('rpc_s', 0.)
    python_s = max(record.get('candidate_python_and_rpc_s', 0.) - tools_s, 0.)
    other_s = max(record.get('wall_s', 0.) - record.get('candidate_python_and_rpc_s', 0.), 0.)
    line = (f"resources: passes/network-morning mean {mean_passes:.2f}, "
            f"max {max_passes:.2f} (limit {pass_cap}); "
            f"wall {record.get('wall_s', 0.):.0f} s = tools {tools_s:.0f} s + "
            f"your Python {python_s:.0f} s + evaluator {other_s:.0f} s")
    if memory_ratio is not None:
        line += f"; memory {memory_ratio:.1f}x params"
    out.append(line)
    out.append('=== end feedback ===')
    return '\n'.join(out)


# ---- v4: feedback against the PARENT rule ---------------------------------------------------
# One validation stretch (clues, no reward) and hidden-test stretches (score only). Everything
# here is arithmetic on per-day numbers the grader already returned; numpy only, so the loop
# calls it on its own machine with the parent's stored digest.

LEAVE_OUT_DAYS = 5
RANGE_PERCENTILES = (5., 95.)
RANGE_DRAWS = 1000
_DAY_KEYS = ('sse', 'energy', 'fy', 'ff', 'prev_target_sd', 'sse_before_update',
             'prev_sse_after_update')


def digest(record):
    """What must be kept of a grade to compare a later child with it: per-day sums only."""
    if record.get('status') != 'ok':
        return {'status': record.get('status'),
                'failure': (record.get('failure') or {}).get('message')}
    daily = record['daily']
    out = {'status': 'ok', 'weighted_r2': record['weighted_r2'],
           'drift': record.get('drift'), 'diagnostics': record.get('diagnostics')}
    for key in _DAY_KEYS:
        out[key] = [d.get(key) for d in daily]
    return out


def _calibration_digest(calibration):
    """The baseline rule in digest form, for a rule that has no parent."""
    return {'status': 'ok', 'weighted_r2': calibration['r2_base'],
            'sse': calibration['base_day_sse'], 'energy': calibration['base_day_energy']}


def u_of(r2, calibration):
    return (r2 - calibration['r2_noadapt']) / (calibration['r2_base'] - calibration['r2_noadapt'])


def _gap(calibration):
    return calibration['r2_base'] - calibration['r2_noadapt']


def change_draws(child, parent, calibration, draws=RANGE_DRAWS, block=PAIRED_BLOCK, seed=0):
    """(change in u, bootstrap draws of it): child minus parent on the same days.

    Paired day-block bootstrap: both rules are resampled on the same 5-day blocks; the 0-1
    scale's denominator is the calibration's fixed gap.
    """
    c_sse = np.asarray(child['sse'], float); p_sse = np.asarray(parent['sse'], float)
    energy = np.asarray(child['energy'], float)
    n = len(c_sse)
    starts = np.arange(0, n, block)
    rng = np.random.default_rng(seed)
    gap = _gap(calibration)
    values = np.empty(draws)
    for d in range(draws):
        pick = rng.integers(0, len(starts), len(starts))
        index = np.concatenate([np.arange(starts[p], min(starts[p] + block, n)) for p in pick])
        values[d] = (p_sse[index].sum() - c_sse[index].sum()) / energy[index].sum() / gap
    return float((p_sse.sum() - c_sse.sum()) / energy.sum() / gap), values


def _range_text(change, values):
    lo, hi = np.percentile(values, RANGE_PERCENTILES)
    call = ('better' if lo > 0 else 'worse' if hi < 0 else 'direction unclear')
    return f"{change:+.3f}, likely range {lo:+.3f} to {hi:+.3f}: {call}"


def leave_out_change(child, parent, calibration, k=LEAVE_OUT_DAYS):
    """The change in u without the k days where the child gained most over the parent.

    Both rules and both references are rescored on the remaining days. One-sided by
    construction: it can only be lower than the full change.
    """
    c = np.asarray(child['sse'], float); p = np.asarray(parent['sse'], float)
    e = np.asarray(child['energy'], float)
    keep = np.argsort(p - c)[:-k] if k else np.arange(len(c))
    b = np.asarray(calibration['base_day_sse'], float)[keep]
    na = np.asarray(calibration['noadapt_day_sse'], float)[keep]
    gap = (na.sum() - b.sum()) / e[keep].sum()
    if not gap:
        return None            # the references do not differ on the days left (tiny windows only)
    return float((p[keep].sum() - c[keep].sum()) / e[keep].sum() / gap)


def update_worth(d, calibration):
    """Before/after-update forecasts of each day: (share of mornings helped, worth in u,
    share of yesterday's error removed). None without the grader's extra forwards."""
    rows = [(a, b, pa, pb) for a, b, pa, pb in zip(
        d['sse'][1:], (d.get('sse_before_update') or [])[1:],
        (d.get('prev_sse_after_update') or [])[1:], d['sse'][:-1]) if b is not None]
    if not rows:
        return None
    after, before, prev_after, prev_before = (np.asarray(v, float) for v in zip(*rows))
    energy = float(np.sum(d['energy']))
    return (float(np.mean(after < before)),
            float((before.sum() - after.sum()) / energy / _gap(calibration)),
            float(1 - prev_after.sum() / prev_before.sum()))


def volatility_groups(child, parent, calibration):
    """(calm, average, volatile) contributions to the change in u; they add up to it.

    Groups are thirds of yesterday's weighted target s.d., cutoffs fixed in the calibration.
    """
    cuts = calibration.get('tercile_cutoffs')
    sd = child.get('prev_target_sd')        # the same data as the calibration's, by day
    if not cuts or not sd:
        return None
    group = np.array([1 if v is None else 0 if v <= cuts[0] else 1 if v <= cuts[1] else 2
                      for v in sd])
    gain = np.asarray(parent['sse'], float) - np.asarray(child['sse'], float)
    scale = float(np.sum(child['energy'])) * _gap(calibration)
    return tuple(float(gain[group == g].sum() / scale) for g in range(3))


def best_multiplier(d, calibration):
    """(k, gain in u) of the one multiplier on all forecasts that scores best on these days."""
    if not d.get('fy') or d['fy'][0] is None:
        return None
    fy = float(np.sum(d['fy'])); ff = float(np.sum(d['ff']))
    if ff <= 0:
        return None
    k = fy / ff
    # sse(k) = k^2 ff - 2 k fy + energy, so sse(1) - sse(k) = ff (1 - k)^2.
    return k, float(ff * (1 - k) ** 2 / np.sum(d['energy']) / _gap(calibration))


def _drift_line(d):
    drift = d.get('drift') or {}
    if not drift:
        return None
    mean = lambda g: float(np.mean([v.get(g, 0.) for v in drift.values()]))
    return (f"Weights changed from start to end by: core {mean('gru'):.0%}, "
            f"heads {mean('heads'):.0%}, output layer {mean('out'):.0%}.")


def render_v4(validation, validation_calibration, tests, validation_parent=None, tried=()):
    """The feedback shown with a parent rule.

    validation / validation_parent: digest() of the rule and of the rule it was edited from
        on the validation stretch (parent None for a root rule: compared with the baseline).
    tests: [(digest, parent_digest_or_None, calibration)] per hidden-test stretch.
    tried: [(one-line description, hidden-test change or None, failure text or None)].
    No day index, date or day count is ever printed.
    """
    root = validation_parent is None
    other = 'the baseline' if root else 'the earlier rule'
    for d, parent, calibration in [(validation, validation_parent, validation_calibration), *tests]:
        lengths = {len(d['sse']), len(calibration['base_day_sse']),
                   len((parent or d)['sse'])}
        if len(lengths) != 1:
            raise ValueError(f'rule, parent and calibration cover different days: {sorted(lengths)}')
    out = ['## Feedback on the parent rule',
           'Scores: 0 = never updating the networks, 1 = the baseline daily update.']
    if not root:
        out.append('"Earlier rule" = the rule this one was edited from.')
    out += ['', '### Reward (hidden test days; score only)']
    scores, changes, pooled = [], [], None
    for i, (d, parent, calibration) in enumerate(tests):
        scores.append(u_of(d['weighted_r2'], calibration))
        change, values = change_draws(d, parent or _calibration_digest(calibration),
                                      calibration, seed=i)
        changes.append(change)
        pooled = values if pooled is None else pooled + values
    if scores:
        out.append(f"Score {np.mean(scores):.3f}. Change from {other}: "
                   + _range_text(float(np.mean(changes)), pooled / len(tests)) + '.')
    out += ['', '### Clues (validation days: different days, not part of the reward)',
            'Use these to understand the rule. A change that only helps here does not count.', '']
    cal = validation_calibration
    ref = validation_parent or _calibration_digest(cal)
    change, values = change_draws(validation, ref, cal)
    out.append(f"1. Overall: {u_of(validation['weighted_r2'], cal):.3f}. "
               f"Change from {other}: " + _range_text(change, values) + '.')
    without = leave_out_change(validation, ref, cal)
    if without is not None:
        out.append(f"   Leaving out the {LEAVE_OUT_DAYS} days where it gained most over {other}: "
                   f"{without:+.3f} (this figure can only be lower).")
    worth = update_worth(validation, cal)
    if worth:
        out += ['', "2. Does each morning's update help that same day's forecasts?",
                "   Each day is predicted twice: with the networks before that morning's "
                'update, and after it.',
                f"   The update helped on {worth[0]:.0%} of mornings and is worth "
                f"{worth[1]:+.3f} on the score scale."]
        earlier = update_worth(validation_parent, cal) if not root else None
        if earlier:
            out.append(f"   Earlier rule: {earlier[0]:.0%} of mornings, {earlier[1]:+.3f}.")
        line = (f"   On yesterday's data (what it just learned from), error fell "
                f"{worth[2]:.1%}")
        out.append(line + (f" (earlier rule {earlier[2]:.1%})." if earlier else '.'))
    groups = volatility_groups(validation, ref, cal)
    if groups:
        out += ['', "3. After calm, average or volatile days (grouped by the size of "
                    "yesterday's moves):",
                f"   change from {other} {groups[0]:+.3f} / {groups[1]:+.3f} / "
                f"{groups[2]:+.3f} (the three add up to the overall change)."]
    best = best_multiplier(validation, cal)
    if best:
        k, gain = best
        size = ('about the right size' if abs(1 / k - 1) < 0.005 else
                f"{abs(1 / k - 1):.0%} too {'large' if k < 1 else 'small'}")
        out += ['', f"4. Forecast size: forecasts are {size}. Multiplying them all by "
                    f"{k:.2f} would add {gain:+.3f}."]
    moves = []
    diag = validation.get('diagnostics') or {}
    if diag.get('clip_calls'):
        moves.append(f"tools.clip_by_global_norm actually clipped on "
                     f"{diag['clip_active'] / diag['clip_calls']:.0%} of its calls.")
    drift = _drift_line(validation)
    if drift:
        moves.append(drift)
    if moves:
        out += ['', '5. How much the rule moves the networks: ' + moves[0]]
        out += ['   ' + m for m in moves[1:]]
    if tried:
        out += ['', '### Already tried from this rule (hidden-test result for each)']
        for text, delta, failure in tried:
            if failure:
                out.append(f"- {text}: failed, {failure}")
            else:
                call = 'better' if delta > 0.005 else 'worse' if delta < -0.005 else 'about the same'
                out.append(f"- {text}: {delta:+.3f} ({call})")
    return '\n'.join(out)
