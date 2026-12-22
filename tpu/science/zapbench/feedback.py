"""Client-side score, reward and feedback text for ZAPBench grades (not part of the farm hash).

score  = frame-32 MAE on the search block (lower is better)
reward = clip(0.5 + (seed-program frame-32 MAE - score) / REWARD_SCALE, 0.01, 1); failures and implausible scores 0
"""
from __future__ import annotations

import json
import math

from . import settings as S

NOISE_H32 = 0.0004      # same program, different seed: sd of the frame-32 MAE difference (12-21 pilot, 6 pairs)


def baseline():
    return json.loads(S.BASELINE.read_text())


def baseline_score():
    return float(baseline()['mae_h32'])


def score_of(result):
    if result.get('status') != 'ok' or result.get('mae_h32') is None:
        return None
    v = float(result['mae_h32'])
    return v if math.isfinite(v) else None


def implausible(score):
    return score is not None and score < S.IMPLAUSIBLE_MAE


def leak_flag(result):
    """Leak guard (a) (settings.LEAK_GUARD, off until the user decides): True when the head/tail error ratio of the
    search windows deviates more than 5% from the seed program's (baseline.json head_tail_ratio)."""
    if not S.LEAK_GUARD:
        return False
    ratio, ref = result.get('head_tail_ratio'), baseline().get('head_tail_ratio')
    return bool(ratio and ref and abs(ratio / ref - 1.0) > 0.05)


def reward_of(score):
    if score is None or implausible(score):
        return 0.0
    return round(min(1.0, max(0.01, 0.5 + (baseline_score() - score) / S.REWARD_SCALE)), 4)


def block(result):
    """The feedback block stored as the program's observation."""
    L = ['=== Evaluator feedback ===']
    if result.get('status') != 'ok':
        L += [f"status: {result.get('status')} (phase: {result.get('phase', '?')}) | reward 0",
              f"error: {str(result.get('message', ''))[:1200]}"]
        return '\n'.join(L + ['=== end feedback ==='])
    sc = score_of(result)
    if implausible(sc):
        L += [f'status: rejected | reward 0 | frame-32 MAE {sc:.5f} is implausibly low for a forecaster; the program '
              f'appears to use information it must not (other rows of predict_inputs or targets).']
        return '\n'.join(L + ['=== end feedback ==='])
    base = baseline_score()
    L.append(f'status: ok | reward {reward_of(sc)} | frame-32 MAE {sc:.5f} (starting program {base:.5f}, '
             f'{sc - base:+.5f}; a difference under ~{2 * NOISE_H32:.4f} is within seed noise)')
    L.append('MAE by frames ahead: ' + ', '.join(f"{s}: {result[f'mae_h{s}']:.5f}" for s in S.REPORT_STEPS
                                               if result.get(f'mae_h{s}') is not None))
    pc = result.get('mae_h32_per_cond')
    if pc:
        L.append('frame-32 MAE per stimulus condition: ' + ', '.join(f'{x:.4f}' for x in pc))
    t = [f"forecast() took {result.get('forecast_s')}s of {S.TIME_BUDGET_S:.0f}s"]
    if result.get('compile_s') is not None:
        t.append(f"of which XLA compile {result.get('compile_s')}s")
    L.append('time: ' + ', '.join(t))
    info = result.get('program_info')
    if info:
        L.append('LAST_INFO: ' + ', '.join(f'{k}={v}' for k, v in list(info.items())[:16])[:600])
    return '\n'.join(L + ['=== end feedback ==='])


def static_block(message):
    return '\n'.join(['=== Evaluator feedback ===', 'status: invalid (phase: static) | reward 0',
                      f'error: {message[:1200]}', '=== end feedback ==='])
