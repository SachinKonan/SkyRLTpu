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
