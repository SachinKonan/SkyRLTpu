"""Trusted validator for HorizonMath ``keich_thin_triangles_128`` (thin-triangle Kakeya, 128 slopes).

Triangle i (slope a_i = i/128, width delta = 1/128) has, at every x in [0, 1], the vertical
cross-section [a_i*x + b_i - delta*(1 - x), a_i*x + b_i]. The score is the area of the union
of the 128 triangles (lower is better).

Three implementations, all over the same intercepts:

- ``kakeya_area`` (float64, numpy): the HorizonMath validator's algorithm, operation for
  operation: every crossing in (0, 1) of the 256 endpoint lines, crossings closer than 1e-14
  merged, the union length at each crossing (sorted-interval merge), exact trapezoid
  integration. Sums run in the validator's order (cumsum), so it reproduces the official
  float64 value, not just its math. ``kakeya_area``, ``union_length`` and their helpers are
  self-contained (only ``np``): the environment prepends their exact source to every
  candidate, so the candidate's ``kakeya_area`` is the grader's.
- ``exact_area`` (rational): the same integral with no rounding and no crossing merge, over the
  float64 intercepts read as exact dyadic rationals. Every crossing lies on one integer grid,
  so it runs on Python integers; the result is a ``Fraction``.
- ``diagnostics``: per-x-band union lengths and per-slope-block exclusive areas for feedback.
"""
from fractions import Fraction
import math

import numpy as np

N = 128
B_LIMIT = 4.0
# Keich's Theorem 1 construction at n = 7, exactly (HorizonMath validator docstring).
KEICH_AREA = Fraction(191403, 1605632)
KEICH = float(KEICH_AREA)
ALPHAEVOLVE_AREA = 0.1148103258186177   # official HorizonMath baseline
RECORD_AREA = 0.1091479892              # GPT-5.4 Pro (HorizonMath), certificate not public
TIE = 1e-12                             # |dA| below this is a tie; also the float64 vs exact tolerance
MERGE = 1e-14                           # the validator's crossing-merge distance


# ---- prepended to candidates (self-contained: numpy as np only) -------------------------------

def _kakeya_union_lengths(b, xs, a=None):
    """Union length of the cross-sections [a_i x + b_i - d(1 - x), a_i x + b_i] at every x in xs.

    a defaults to i/len(b) with d = 1/len(b); an explicit a (a subset of the 128 slopes) uses
    d = 1/128. Intervals are merged in order of their lower end; each component's length (its reach
    minus its start) is summed in that order, as the HorizonMath validator does, so the float64
    result is the validator's. Tied lower ends cannot change it.
    """
    b = np.asarray(b, dtype=np.float64).ravel()
    xs = np.asarray(xs, dtype=np.float64).ravel()
    n = b.shape[0]
    if a is None:
        a, delta = np.arange(n, dtype=np.float64) / n, 1.0 / n
    else:
        delta = 1.0 / 128.0
    out = np.empty(xs.shape[0], dtype=np.float64)
    for start in range(0, xs.shape[0], 512):
        x = xs[start:start + 512, None]
        top = a * x + b
        bot = top - delta * (1.0 - x)
        order = np.argsort(bot, axis=1)
        lo = np.take_along_axis(bot, order, axis=1)
        reach = np.maximum.accumulate(np.take_along_axis(top, order, axis=1), axis=1)
        starts = np.ones(lo.shape, dtype=bool)
        np.greater(lo[:, 1:], reach[:, :-1], out=starts[:, 1:])
        ends = np.ones(lo.shape, dtype=bool)
        ends[:, :-1] = starts[:, 1:]
        # lo is ascending, so the running max of component starts is the current component's start.
        first = np.maximum.accumulate(np.where(starts, lo, -np.inf), axis=1)
        out[start:start + 512] = np.cumsum(np.where(ends, reach - first, 0.0), axis=1)[:, -1]
    return out


def _kakeya_breakpoints(b, a=None):
    """Sorted x in [0, 1]: 0, 1 and every crossing of two endpoint lines, merged within 1e-14."""
    b = np.asarray(b, dtype=np.float64).ravel()
    n = b.shape[0]
    if a is None:
        a, delta = np.arange(n, dtype=np.float64) / n, 1.0 / n
    else:
        delta = 1.0 / 128.0
    slopes = np.empty(2 * n)
    consts = np.empty(2 * n)
    slopes[0::2], slopes[1::2] = a, a + delta
    consts[0::2], consts[1::2] = b, b - delta
    j, k = np.triu_indices(2 * n, 1)
    ds = slopes[j] - slopes[k]
    keep = np.abs(ds) >= 1e-15
    xc = (consts[k[keep]] - consts[j[keep]]) / ds[keep]
    xc = xc[(xc > 0.0) & (xc < 1.0)]
    xs = np.sort(np.concatenate((np.array([0.0, 1.0]), xc)))
    # Keep x only if it is more than 1e-14 above the last kept x (a sequential rule). A gap above
    # 1e-14 always keeps; only runs of small gaps need the walk.
    mask = np.ones(xs.shape[0], dtype=bool)
    last, previous = 0.0, -2
    for i in np.flatnonzero(np.diff(xs) <= 1e-14) + 1:
        if i - 1 != previous:
            last = xs[i - 1]
        if xs[i] - last > 1e-14:
            last = xs[i]
        else:
            mask[i] = False
        previous = i
    return xs[mask]


def kakeya_area(b):
    """Area of the union of the 128 thin triangles with intercepts b (the grader's float64 value)."""
    xs = _kakeya_breakpoints(b)
    lengths = _kakeya_union_lengths(b, xs)
    return float(np.cumsum(0.5 * (lengths[:-1] + lengths[1:]) * (xs[1:] - xs[:-1]))[-1])


def union_length(b, x):
    """Union length of the 128 cross-sections at one x in [0, 1]."""
    return float(_kakeya_union_lengths(b, [float(x)])[0])


PREAMBLE_FUNCTIONS = (_kakeya_union_lengths, _kakeya_breakpoints, kakeya_area, union_length)


# ---- trusted-side only ---------------------------------------------------------------------------

def _subset_area(b, indices):
    """Float64 union area of the triangles in ``indices`` only (slopes keep their i/128)."""
    b = np.asarray(b, dtype=np.float64)
    indices = np.asarray(indices)
    a = indices.astype(np.float64) / N
    xs = _kakeya_breakpoints(b[indices], a)
    lengths = _kakeya_union_lengths(b[indices], xs, a)
    return float(np.sum(0.5 * (lengths[:-1] + lengths[1:]) * (xs[1:] - xs[:-1])))


def _lcm_1_to(n):
    value = 1
    for k in range(2, n + 1):
        value = value * k // math.gcd(value, k)
    return value


LCM = _lcm_1_to(N)


def exact_area(b, deadline=None):
    """Exact union area (a Fraction) of the triangles over the float64 intercepts b, no rounding.

    Each b_i is the dyadic rational it stores. With every constant scaled by 2^E (E covers all
    denominators and delta = 2^-7), endpoint line j is y = s_j x / 128 + C_j / 2^E with integer
    slope s_j (i for the top of triangle i, i + 1 for its bottom) and integer C_j. Two lines cross
    at X / XD with X = (C_k - C_j) * (LCM / (s_j - s_k)) an integer, XD = LCM * 2^E / 128: one
    common grid, so crossings sort and deduplicate exactly as integers. At X every endpoint is
    (s_j X + C_j LCM) / (LCM 2^E), so the union length is an integer over a fixed denominator,
    and the trapezoid sum is one integer. ``deadline`` (time.monotonic) bounds adversarial inputs.
    """
    import time
    ratios = [float(v).as_integer_ratio() for v in b]
    if len(ratios) != N:
        raise ValueError(f'need {N} intercepts')
    exponent = max(7, max(den.bit_length() - 1 for _, den in ratios))
    top = [num << (exponent - (den.bit_length() - 1)) for num, den in ratios]
    unit = 1 << (exponent - 7)
    lines = []
    for i in range(N):
        lines.append((i, top[i]))
        lines.append((i + 1, top[i] - unit))
    xd = (LCM >> 7) << exponent
    steps = [LCM // d if d > 0 else -(LCM // -d) for d in range(-N, N + 1) if d]
    step = dict(zip([d for d in range(-N, N + 1) if d], steps))
    grid = {0, xd}
    for j in range(2 * N):
        sj, cj = lines[j]
        for k in range(j + 1, 2 * N):
            sk, ck = lines[k]
            d = sj - sk
            if d:
                x = (ck - cj) * step[d]
                if 0 < x < xd:
                    grid.add(x)
    if deadline is not None and time.monotonic() > deadline:
        raise TimeoutError('exact recheck deadline')
    grid = sorted(grid)
    hi_c = [c * LCM for c in top]
    lo_c = [(c - unit) * LCM for c in top]
    order_i = list(range(N))
    total = 0
    previous_x = previous_u = None
    for count, x in enumerate(grid):
        lo = [(i + 1) * x + c for i, c in zip(order_i, lo_c)]
        hi = [i * x + c for i, c in zip(order_i, hi_c)]
        u = 0
        cur_l = cur_r = None
        for i in sorted(order_i, key=lo.__getitem__):
            low, high = lo[i], hi[i]
            if cur_r is None:
                cur_l, cur_r = low, high
            elif low > cur_r:
                u += cur_r - cur_l
                cur_l, cur_r = low, high
            elif high > cur_r:
                cur_r = high
        u += cur_r - cur_l
        if previous_x is not None:
            total += (previous_u + u) * (x - previous_x)
        previous_x, previous_u = x, u
        if deadline is not None and count % 1024 == 0 and time.monotonic() > deadline:
            raise TimeoutError('exact recheck deadline')
    return Fraction(total, 2 * xd * LCM << exponent)


def check_intercepts(value):
    """(intercepts as floats, None) or (None, error) for a returned value: 128 finite, |b| <= 4."""
    if not isinstance(value, list):
        return None, 'run() must return a flat list of 128 numbers'
    if any(isinstance(v, list) for v in value):
        return None, 'run() must return a flat list of 128 numbers, not a nested list'
    if len(value) != N:
        return None, f'returned {len(value)} values, need {N}'
    bad_type = [i for i, v in enumerate(value) if isinstance(v, bool) or not isinstance(v, (int, float))]
    if bad_type:
        return None, f'non-numeric intercept at i={bad_type[0]}'
    values = [float(v) for v in value]
    bad = [i for i, v in enumerate(values) if not math.isfinite(v)]
    if bad:
        return None, f'{len(bad)} non-finite intercepts (first at i={bad[0]})'
    far = [i for i, v in enumerate(values) if abs(v) > B_LIMIT]
    if far:
        return None, f'{len(far)} intercepts with |b| > {B_LIMIT:g} (first at i={far[0]}, b={values[far[0]]:.6g})'
    return values, None


def diagnostics(b, area):
    """Feedback tables: union length by x-band and exclusive area by slope block (float64)."""
    b = np.asarray(b, dtype=np.float64)
    edges = np.arange(9, dtype=np.float64) / 8
    xs = np.unique(np.concatenate((_kakeya_breakpoints(b), edges)))
    lengths = _kakeya_union_lengths(b, xs)
    pieces = 0.5 * (lengths[:-1] + lengths[1:]) * (xs[1:] - xs[:-1])
    band = np.minimum((0.5 * (xs[:-1] + xs[1:]) * 8).astype(int), 7)
    band_area = np.bincount(band, weights=pieces, minlength=8)
    bands = []
    for k in range(8):
        union_len = band_area[k] * 8
        no_overlap = 1.0 - (k + 0.5) / 8   # mean of sum of widths 128 * delta * (1 - x) over the band
        bands.append(dict(band=k, x0=k / 8, x1=(k + 1) / 8, union_len=float(union_len),
                          no_overlap=no_overlap, overlap_x=float(no_overlap / union_len) if union_len > 0 else None,
                          area_share=float(band_area[k] / area) if area > 0 else None))
    blocks = []
    everything = np.arange(N)
    for k in range(8):
        block = everything[16 * k:16 * (k + 1)]
        rest = np.setdiff1d(everything, block)
        excl = area - _subset_area(b, rest)
        blocks.append(dict(block=k, slopes=[int(block[0]), int(block[-1])], excl_area=float(excl),
                           share=float(excl / area) if area > 0 else None, mean_b=float(b[block].mean()),
                           span_b=float(b[block].max() - b[block].min())))
    return dict(bands=bands, blocks=blocks, breakpoints=int(len(_kakeya_breakpoints(b)) - 2))


def verify(values, *, exact=True, deadline=None):
    """Trusted grade of 128 checked intercepts: float64 area, exact recheck and feedback tables."""
    import time
    started = time.monotonic()
    area = kakeya_area(values)
    float_seconds = time.monotonic() - started
    out = dict(area=area, float_seconds=float_seconds, b_abs_max=float(max(abs(v) for v in values)))
    if exact:
        started = time.monotonic()
        value = exact_area(values, deadline=deadline)
        out.update(exact_area=float(value), exact_fraction_digits=len(str(value.denominator)),
                   exact_diff=abs(float(value - Fraction(area))), exact_seconds=time.monotonic() - started)
        out['exact_ok'] = out['exact_diff'] <= TIE
    started = time.monotonic()
    out['tables'] = diagnostics(values, area)
    out['diagnostics_seconds'] = time.monotonic() - started
    return out


def reward(area):
    """max(1e-6, K / (K + A)) with K = Keich's exact area: Keich 0.5, lower area higher reward."""
    return max(1e-6, KEICH / (KEICH + area))


def keich_intercepts(n_bits=7):
    """Keich's construction: b_i = sum_k ((1 - k) / n) e_k(i) 2^-k, e_1..e_n the bits of i / 2^n."""
    count = 1 << n_bits
    b = np.zeros(count)
    for i in range(count):
        for k in range(1, n_bits + 1):
            bit = (i >> (n_bits - k)) & 1
            b[i] += (1 - k) / n_bits * bit * 2.0 ** (-k)
    return b


NUMPY_COMPAT = "if not hasattr(np, 'trapz'):\n    np.trapz = np.trapezoid"


def preamble(parent_intercepts):
    """Source prepended to every candidate: numpy, the validator functions and the parent state."""
    import inspect
    values = [float(v) for v in parent_intercepts]
    if len(values) != N or not all(math.isfinite(v) for v in values):
        raise ValueError('parent intercepts must be 128 finite floats')
    # numpy 2.x removed np.trapz; the alias keeps programs written for older numpy running (all models alike).
    parts = ['import numpy as np', NUMPY_COMPAT, *(inspect.getsource(f) for f in PREAMBLE_FUNCTIONS),
             'parent_intercepts = np.array([' + ', '.join(repr(v) for v in values) + '], dtype=np.float64)']
    return '\n\n'.join(parts) + '\n\n'


# The gen-0 parent: Keich's construction, emitted with no search, so the baseline is K itself.
SEED_PROGRAM = '''import numpy as np

N = 128


def keich_intercepts(n_bits=7):
    """Keich's dyadic construction for 2**n_bits slopes.

    b_i = sum_k ((1 - k) / n) * e_k(i) * 2**-k, where e_1..e_n are the binary digits of i / 2**n
    (e_1 most significant). Its union area is exactly 191403/1605632 = 0.1192072654.
    """
    b = np.zeros(N)
    for i in range(N):
        for k in range(1, n_bits + 1):
            bit = (i >> (n_bits - k)) & 1
            b[i] += (1 - k) / n_bits * bit * 2.0 ** (-k)
    return b


def run():
    return keich_intercepts().tolist()
'''


def reference_program():
    """Readiness probe for a farm: the seed with Keich as its parent, through the full grading path."""
    return preamble(keich_intercepts()) + SEED_PROGRAM


def check_reference(result):
    """None if a graded reference program came back as Keich's area, verified; else the problem."""
    if not isinstance(result, dict) or result.get('status') != 'ok':
        return f"status {result.get('status') if isinstance(result, dict) else type(result).__name__}: " \
               f"{str((result or {}).get('error'))[:200] if isinstance(result, dict) else ''}"
    verified = result.get('verify') or {}
    if verified.get('exact_ok') is not True:
        return 'exact recheck did not pass'
    if abs(float(verified.get('area', 0.0)) - KEICH) > 1e-15:
        return f"area {verified.get('area')!r} is not Keich's {KEICH!r}"
    return None
