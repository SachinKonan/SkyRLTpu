"""The Jane Street online-update-rule grading family (``janestreet``): every setting in one place.

The evaluator itself (``evaluator/``) is vendored unchanged from js-online-eval (envsjs, branch agent/js-online-eval)
at EVALUATOR_COMMIT. One persistent ``worker_service.py`` per TPU chip (4 per host) owns its chip, its window's
resident days and six networks, and grades candidates sent over a Unix socket (NDJSON). A worker serves exactly one
WINDOW (search or reward): 200 resident days plus the ~21 GB backward pass do not fit one 31 GiB chip, so the reward
pass is its own 100-day worker configuration, never an extension of the search window.

Windows, models and day ranges are parameters (the search window is now the fold-0 models on 1298-1498): edit WINDOWS / CHIP_WINDOWS here. Every file of this package except the client env is covered by
``family_sha256`` and every grade request names it, so a farm never grades with another window or evaluator.

No imports beyond the standard library (the client, the farm's Ray tasks and the supervisor all load it).
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

FAMILY = 'janestreet'
CONTRACT = 'janestreet-v1'
TTD_ENV = 'janestreet_online_update'
EVALUATOR_COMMIT = '300cda8'          # js-online-eval agent/js-online-eval, vendored byte-identical into evaluator/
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
SOURCE_CAP = 8000                     # characters; the worker rejects longer sources (invalid_output)
PASS_CAP = 4.0                        # fwd+bwd passes per network per morning
SECRET = 0                            # dropout-key salt: keys derive from the date and this
CAPACITY = 64                         # symbols per day (static shape)

# One entry per worker configuration. 'calibration' is the make_calibration.py JSON (production path, envsjs) the
# worker reads for the reward and the feedback (r2_noadapt, r2_base, day lists); a worker whose calibration object is
# missing does not start (the farm stays not ready). wall_limit_s bounds one candidate's whole window (envsjs: 1200 s
# for 201 days, 600 s for 100; the pass cap is the real compute control). stream_days keeps the window in host RAM and
# stages one day at a time (any window over ~120 days: 201 resident days + the ~21 GB backward do not fit 31 GiB).
WINDOWS = {
    # User decision 2026-11-28: search = the fold-0 models (trained on 700-1297, fixed 8 epochs, so fitted.npz is
    # epoch 8) on days 1298-1498 (201 days). Superseded: fold-1 epoch-8 on 1499-1598.
    'search': dict(first=1298, last=1498, days='days-cv', normalization='days-cv/fold0-normalization.npz',
                   ckpt='ckpt-fold0', pattern='{arch}-seed{seed}-fold0', checkpoint='fitted.npz',
                   calibration='calibration/calibration-1298-1498-fold0.json', wall_limit_s=1200, stream_days=True),
    # Finalists only (after a run): the reward models trained on 700-1598, scored on the untouched 1599-1698.
    'reward': dict(first=1599, last=1698, days='days-cv', normalization='reward-normalization.npz',
                   ckpt='ckpt-reward', pattern='{arch}-seed{seed}-reward', checkpoint='fitted.npz',
                   calibration='calibration/calibration-1599-1698-reward.json', wall_limit_s=600, stream_days=False),
}
# The client's per-grade cap on top of the window's wall limit (queueing on a busy chip, worker startup).
GRADE_MARGIN_S = 600
# Window of each chip's worker on a grading host (4 chips). All four grade the search window by default; set a chip
# to 'reward' (and rebuild) for the finalist pass.
CHIP_WINDOWS = ('search', 'search', 'search', 'search')
ARCHS = ('stacked', 'dense')
MEMBERS = 3

# Readiness: the seed rule (Evgenia's) graded on every chip must reproduce the calibration's r2_base.
READINESS_TOLERANCE = 1e-9   # envsjs: all 32 v6e chips bitwise identical; chip types differ by ~8e-7, a misconfiguration by >= 1e-3
# Grading is v6e only, and the calibration must come from the same chip type (its device_kind).
DEVICE_KIND = 'TPU v6 lite'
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
