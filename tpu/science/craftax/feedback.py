"""Client-side score, reward and feedback text for Craftax grades (not part of the farm hash)."""
from __future__ import annotations

import json
import math

from . import settings as S

METRIC_LABEL = {
    'success': 'average achievement success % over the 22 achievements',
    'return': 'episode return / 22 x 100',
}


def baseline():
    return json.loads(S.BASELINE.read_text())


def score_of(result, metric=None):
    metric = metric or S.SCORE_METRIC
    if result.get('status') != 'ok':
        return None
    return float(result['success_pct'] if metric == 'success' else result['return_pct'])


def per_seed(result, metric=None):
    metric = metric or S.SCORE_METRIC
    return result.get('success_pct_per_seed' if metric == 'success' else 'return_pct_per_seed') or []


def baseline_score(metric=None):
    metric = metric or S.SCORE_METRIC
    pooled = baseline()['pooled']
    return float(pooled['success_pct'] if metric == 'success' else pooled['return_pct'])


# Reward B (user-approved 2026-12-23): a gentler slope below the baseline, so a program 10-20 points under it still
# ranks above the 0.01 floor (floor at baseline - 24.5 instead of - 9.8). Kept here, not in settings.py, because
# settings.py is in the farm family hash and the reward is client-side only. Above the baseline: S.REWARD_SCALE (20).
REWARD_SCALE_BELOW = 50.0


def reward_of(score, metric=None):
    """clip(0.5 + (score - base) / (20 if score >= base else 50), 0.01, 1); None (an invalid program) -> 0."""
    if score is None:
        return 0.0
    d = score - baseline_score(metric)
    return round(min(1.0, max(0.01, 0.5 + d / (S.REWARD_SCALE if d >= 0 else REWARD_SCALE_BELOW))), 4)


def verdict(delta, se):
    if se is None or se <= 0:
        return 'unclear'
    if delta > 2 * se:
        return 'likely better'
    if delta < -2 * se:
        return 'likely worse'
    return 'unclear'


def block(result, metric=None):
    """The feedback block stored as the program's observation (absolute facts; parent deltas are added at
    prompt time from the tree, see env.render_prompt)."""
    metric = metric or S.SCORE_METRIC
    L = ['=== Evaluator feedback ===']
    if result.get('status') != 'ok':
        L += [f"status: {result.get('status')} (phase: {result.get('phase', '?')}) | reward 0",
              f"error: {str(result.get('message', ''))[:1200]}"]
        return '\n'.join(L + ['=== end feedback ==='])
    sc = score_of(result, metric)
    seeds = per_seed(result, metric)
    K = len(seeds) or result.get('num_seeds', 0)
    sd = (sum((x - sc) ** 2 for x in seeds) / (K - 1)) ** 0.5 if K > 1 else None
    base = baseline_score(metric)
    se_vs_base = (max(sd or 0.0, 3.0) * math.sqrt(1.0 / max(K, 1) + 1.0 / baseline()['pooled']['n_seeds'])
                  if K else None)
    d = sc - base
    lo, hi = d - 2 * se_vs_base, d + 2 * se_vs_base
    L.append(f'status: ok | reward {reward_of(sc, metric)} | score {sc:.1f} '
             f'(score = {METRIC_LABEL[metric]}, episodes ending in the last 100k training steps; {K} training seeds)')
    if seeds:
        srt = sorted(seeds)
        med = (srt[(K - 1) // 2] + srt[K // 2]) / 2
        L.append(f'seed spread: median {med:.1f}, range {min(seeds):.1f}..{max(seeds):.1f}')
    L.append(f'vs baseline ({base:.1f}): {d:+.1f}, likely range {lo:+.1f} to {hi:+.1f}: {verdict(d, se_vs_base)}')
    other = 'return' if metric == 'success' else 'success'
    L.append(f"(for reference: {METRIC_LABEL[other]} = {score_of(result, other):.1f})")
    c = result['curve_return_pct']
    L.append(f'learning curve (episode return / 22 x 100 of episodes ending in each quarter of training): '
             f'0-250k {c[0]:.0f} | 250-500k {c[1]:.0f} | 500-750k {c[2]:.0f} | 750k-1M {c[3]:.0f}')
    a = result['achievements']
    mastered = [k for k, v in a.items() if v >= 75]
    frontier = sorted([(k, v) for k, v in a.items() if 2 <= v < 75], key=lambda kv: -kv[1])
    never = [k for k, v in a.items() if v < 2]
    L.append(f'achievements (% of final-window episodes): reliable (>=75%): {len(mastered)} '
             f"(mean {sum(a[k] for k in mastered) / max(len(mastered), 1):.0f}%)")
    L.append('  frontier: ' + (', '.join(f'{k} {v:.0f}' for k, v in frontier) or 'none'))
    L.append('  rare (<2%): ' + (', '.join(never) or 'none'))
    L.append(f"mean episode length {result['mean_episode_length']:.0f} steps")
    cm = result.get('candidate_metrics_last10pct') or {}
    if cm:
        L.append('your update() metrics (mean over the last 10% of updates): ' + ', '.join(
            f'{k} {v:.4g}' for k, v in list(cm.items())[:32]))
    cap = S.RUN_CAP_FACTOR * S.BASELINE_S_PER_SEED
    pk = result.get('peak_hbm_gib')
    L.append(f"resources: training {result['s_per_seed']:.0f} s per seed of {cap:.0f} s allowed"
             + (f'; memory {pk:.0f} of ~31 GiB for {K} seeds' if pk else '')
             + f"; compile {result['compile_s']:.0f} s of {S.COMPILE_CAP_S:.0f}")
    return '\n'.join(L + ['=== end feedback ==='])


def static_block(message):
    return '\n'.join(['=== Evaluator feedback ===', 'status: invalid (phase: static) | reward 0',
                      f'error: {message}', '=== end feedback ==='])
