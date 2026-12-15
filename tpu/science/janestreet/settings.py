"""The Jane Street online-update-rule grading family (``janestreet``): every setting in one place.

The evaluator itself (``evaluator/``) is vendored unchanged from js-online-eval (envsjs, branch agent/js-online-eval)
at EVALUATOR_COMMIT. One persistent ``worker_service.py`` per TPU chip (4 per host) owns its chip, its window's
resident days and six networks, and grades candidates sent over a Unix socket (NDJSON). A worker serves exactly one
WINDOW: in v2 a window is a practice EPISODE (its own network set, 100 scored days), one episode per chip.

Episodes, models and day ranges are parameters: edit PRACTICE_CUTOFFS / CHIP_WINDOWS here. Every file of this package except the client env is covered by
``family_sha256`` and every grade request names it, so a farm never grades with another window or evaluator.

No imports beyond the standard library (the client, the farm's Ray tasks and the supervisor all load it).
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

FAMILY = 'janestreet'
CONTRACT = 'janestreet-v2'
TTD_ENV = 'janestreet_online_update'
EVALUATOR_COMMIT = '227703f'          # js-online-eval agent/js-v4, vendored byte-identical into evaluator/
HERE = Path(__file__).resolve().parent
EVALUATOR = HERE / 'evaluator'
SEED_RULE = EVALUATOR / 'prompts' / 'seed_evgenia_rule.py'
# envsjs's candidate-facing prompt, written against the implemented interface (placeholders N_DAYS, WALL_LIMIT_S, SOURCE_CAP).
PROMPT = EVALUATOR / 'prompts' / 'janestreet_online_update.md'

# The stack the reproduction gate and parity were measured on (envsjs, running v6e worker, 2026-11-28): python 3.10.12,
# jax/jaxlib 0.4.38, numpy 2.2.6, libtpu 0.0.7, libtpu-nightly 0.1.dev20241010+nightly.cleanup. Another stack is a new
# parity question (rerun the reproduction check first).
JAX_PIN = 'jax[tpu]==0.4.38'
PACKAGES = ('jax[tpu]==0.4.38', 'jaxlib==0.4.38', 'numpy==2.2.6', 'libtpu==0.0.7',
            'libtpu-nightly==0.1.dev20241010+nightly.cleanup')
LIBTPU_INDEX = 'https://storage.googleapis.com/jax-releases/libtpu_releases.html'
VENV_PYTHON = '3.10'
JAX_VERSION = '0.4.38'

BUCKET = 'gs://sk7524-tinker-tpu-us-east5/janestreet'
SOURCE_CAP = 4000                     # characters; the worker rejects longer sources (invalid_output)
PASS_CAP = 3.0                        # fwd+bwd passes per network per morning
SECRET = 0                            # dropout-key salt: keys derive from the date and this
CAPACITY = 64                         # symbols per day (static shape)

# v2 (user, 2026-12-11): practice episodes. Episode pT = the six networks trained on days 700..T (normalization from
# 700..T only, cutoff-day tail masked), scored on the next 100 days. One worker configuration per episode; a rule is
# screened on one episode and, if promoted, graded on the other three (env.py). Every episode has its own calibration
# (r2_noadapt, r2_base and the baseline's per-day sse/energy for the per-rule paired s.e.), made on DEVICE_KIND.
# The selection episode (T=1397) and the finals (T=1498 fresh seeds on 1499-1598; 1599-1698) are never served by a
# farm: envsjs grades them offline after a run.
EPISODE_DAYS = 100
PRACTICE_CUTOFFS = (997, 1097, 1197, 1297)


def _episode(cutoff):
    tag = f't{cutoff}'
    return dict(tag=tag, first=cutoff + 1, last=cutoff + EPISODE_DAYS, days='days-cv',
                normalization=f'sets/{tag}/normalization.npz', ckpt=f'sets/{tag}/ckpt',
                pattern='{arch}-seed{seed}-' + tag, checkpoint='fitted.npz',
                calibration=f'calibration/v4/{tag}-{cutoff + 1}-{cutoff + EPISODE_DAYS}.json',
                wall_limit_s=600, stream_days=False)


WINDOWS = {f'p{cutoff}': _episode(cutoff) for cutoff in PRACTICE_CUTOFFS}
PRACTICE = tuple(WINDOWS)             # ('p997', 'p1097', 'p1197', 'p1297'), the order of every per-episode vector
# v4 (user, 2026-12-13): every rule is scored on the two hidden-test stretches (score only; reward = sigmoid of the
# mean u); a rule picked as a parent is also graded once on the validation stretch with spec['diagnostics'] (the
# clue block of feedback.render_v4, no reward). p997 is not used by the v4 loop. The v4 calibrations add the
# calm/average/volatile cutoffs; their r2_base / r2_noadapt and per-day terms are bit-identical to calibration/v2.
VALIDATION = 'p1297'
HIDDEN_TESTS = ('p1097', 'p1197')
# The client's per-grade cap on top of the window's wall limit (queueing on a busy chip, worker startup).
GRADE_MARGIN_S = 600
# Window of each chip's worker on a grading host (4 chips). v4 (train-faster's map, 15 v6e hosts): hidden tests on
# every chip but one validation chip on each of three hosts; even and odd hosts mirror each other so the two hidden
# tests get the same number of chips. p997 is served by no v4 farm.
# A validation grade blocks a parent's whole step, so validation chips live only on NON-PREEMPTIBLE slices: a spot
# host taken away mid-grade would stall a step until the farm came back, while a lost hidden-test grade is simply
# regraded elsewhere by the transport. Hostnames are t1v-n-<slice>-w-<index>.
VALIDATION_SLICES = ('e90d80f2', '261d6877')      # the two reserved v6e-128 slices (8qhe, 4qbm)
# One validation chip (chip 0) on every VALIDATION_EVERY-th host of such a slice, so a slice of ~30 hosts carries
# ~7 of them and losing one slice cannot take the count to zero. 3 chips served ~16 parent grades per step across
# 2 runs; more runs or shorter steps need more, hence one per four hosts rather than a fixed list.
VALIDATION_EVERY = 4
VALIDATION_OFFSET = 3                             # index % VALIDATION_EVERY == OFFSET -> h03, h07, h11, h15, ...


def is_validation_host(index, slice_id=None):
    """Whether host ``index`` of ``slice_id`` serves the validation stretch on its chip 0."""
    if index is None:
        return False
    if slice_id is not None and slice_id not in VALIDATION_SLICES:
        return False
    return index % VALIDATION_EVERY == VALIDATION_OFFSET


def host_slice(hostname=None):
    """The slice id in a TPU hostname 't1v-n-<slice>-w-<index>', or '' if the name has no such part."""
    import socket
    parts = (hostname or socket.gethostname()).split('-')
    return parts[2] if len(parts) > 3 and parts[0] == 't1v' else ''
V4_HOSTS = (*range(13), 14, 16)      # v6e-128 slice 8qhe: h00-h12, h14, h16 (h13 serves another family)


def host_index(hostname=None):
    """This host's index on its slice: env JANESTREET_HOST_INDEX, else the hostname suffix ``-w-<n>``, else None."""
    value = os.environ.get('JANESTREET_HOST_INDEX')
    if value is None:
        import socket
        tail = (hostname or socket.gethostname()).rsplit('-w-', 1)
        value = tail[1] if len(tail) == 2 else ''
    return int(value) if str(value).isdigit() else None


CHIPS_PER_HOST = 4                    # a v6e-128 or v5p host; a v6e-8 is a single host with 8 chips


def host_chips():
    """How many TPU chips this host has: env JANESTREET_CHIPS, else the /dev/vfio device count, else CHIPS_PER_HOST.

    Read without jax so every process that imports this module (supervisor, Ray workers, bootstrap) agrees on the
    chip count, and a v6e-8 host serves all 8 chips instead of leaving half idle.
    """
    value = os.environ.get('JANESTREET_CHIPS')
    if value and value.isdigit() and int(value) > 0:
        return int(value)
    try:
        n = len([p for p in os.listdir('/dev/vfio') if p.isdigit()])
    except OSError:
        n = 0
    return n or CHIPS_PER_HOST


def chip_windows(index=None, chips=None, slice_id=None):
    """The window of each chip of host ``index`` (default: this host; a non-farm machine gets host 0's).

    The hidden-test windows alternate in pairs and the pattern repeats to however many chips the host has, so the
    two stretches always get the same number of chips on an even chip count. A validation host keeps p1297 on chip 0.
    """
    if index is None:
        # Per-host override, e.g. JANESTREET_CHIP_WINDOWS="p1297,p1097,p1197,p1097". It must then be set for EVERY
        # process of the host that loads this module (supervisor, Ray workers, bootstrap), which is why the default
        # below is derived from the hostname instead.
        named = tuple(w for w in os.environ.get('JANESTREET_CHIP_WINDOWS', '').split(',') if w)
        if named:
            unknown = [w for w in named if w not in WINDOWS]
            if unknown:
                raise ValueError(f'JANESTREET_CHIP_WINDOWS must name windows of {sorted(WINDOWS)}, got {named}')
            if len(named) != (chips or host_chips()):
                raise ValueError(f'JANESTREET_CHIP_WINDOWS names {len(named)} windows, this host has '
                                 f'{chips or host_chips()} chips')
            return named
        index = host_index()
        slice_id = host_slice()
    n = chips or host_chips()
    hidden = (('p1097', 'p1097', 'p1197', 'p1197') if not (index or 0) % 2 else
              ('p1197', 'p1197', 'p1097', 'p1097'))
    if is_validation_host(index, slice_id):
        # chip 0 validates; the rest of the host's chips keep the hidden-test pattern
        return (VALIDATION,) + tuple(hidden[i % len(hidden)] for i in range(n - 1))
    return tuple(hidden[i % len(hidden)] for i in range(n))


CHIP_WINDOWS = chip_windows()
ARCHS = ('stacked', 'dense')
MEMBERS = 3

# Readiness: the seed rule (Evgenia's) graded on every chip must reproduce the calibration's r2_base.
READINESS_TOLERANCE = 1e-9   # envsjs: all 32 v6e chips bitwise identical; chip types differ by ~8e-7, a misconfiguration by >= 1e-3
# Grading may run on any chip kind listed here, and a grade's calibration must come from the SAME kind: a rule's R^2
# differs by about 8e-7 between kinds, which is 1e-3 of an episode's baseline-vs-no-update gap, so u is comparable
# across kinds only when each kind has its own calibration. The readiness gate (grade.check_reference) still demands
# the seed rule to reproduce that calibration's r2_base to READINESS_TOLERANCE on every chip.
DEVICE_KINDS = ('TPU v6 lite', 'TPU v5')      # exactly what jax reports: a v5p host says 'TPU v5'
DEVICE_KIND = DEVICE_KINDS[0]              # the kind monitor and final-test grades must use (v6e), and the default
# Calibrations are stored per chip kind: calibration/v4/<slug>/<tag>-<first>-<last>.json, slug from the device kind.
CALIBRATION_ROOT = 'calibration/v4'


def kind_slug(device_kind=None):
    """Bucket folder for a chip kind: 'TPU v6 lite' -> 'tpu-v6-lite'."""
    return (device_kind or DEVICE_KIND).lower().replace(' ', '-')


def calibration_object(name, device_kind=None):
    """Bucket path of one window's calibration for a chip kind."""
    w = window(name)
    return f"{CALIBRATION_ROOT}/{kind_slug(device_kind)}/{w['tag']}-{w['first']}-{w['last']}.json"
# Per-host state (sockets, locks, staged data, venv): one Jane Street farm per host.
STATE = Path(os.environ.get('JANESTREET_STATE') or Path.home() / '.cache' / 'janestreet')

# Files whose bytes do not change how a candidate is graded (client side).
CLIENT_ONLY = frozenset({'env.py'})


def window(name):
    if name not in WINDOWS:
        raise ValueError(f'unknown janestreet window {name!r}; have {sorted(WINDOWS)}')
    return dict(WINDOWS[name], name=name)


def family_files(root=HERE):
    root = Path(root)
    return sorted(p for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts
                  and p.suffix in ('.py', '.sh') and p.relative_to(root).as_posix() not in CLIENT_ONLY)


def family_sha256(root=HERE):
    """Hash of everything a janestreet grade depends on in code: the vendored evaluator, the Ray task, the supervisor
    and these settings (windows, checkpoints, caps, chip layout). Not the staged data or calibration bytes; those are
    recorded per grade (calibration_sha256)."""
    root = Path(root)
    digest = hashlib.sha256()
    for path in family_files(root):
        digest.update(path.relative_to(root).as_posix().encode() + b'\0' + path.read_bytes() + b'\0')
    return digest.hexdigest()


def socket_path(chip):
    return STATE / 'run' / f'chip{chip}.sock'


def lock_path(chip):
    return STATE / 'run' / f'chip{chip}.lock'


def ready_path(chip):
    return STATE / 'run' / f'chip{chip}.ready.json'


def staged(name):
    """Local folder of one window's staged inputs."""
    return STATE / 'data' / name
