"""The ZAPBench whole-brain forecasting grading family (``zapbench``): every setting in one place.

The LLM writes a whole forecaster, ``forecast(X_train, predict_inputs, X_train_condition_lengths, random_state,
time_budget_s) -> Y_pred`` (the SimpleTES contract, see prompt.md). A grade trains it from scratch on one TPU v6e chip
within TIME_BUDGET_S and scores the 32nd predicted frame (MAE) on the search block.

Data (data.py): only ZAPBench's official TRAIN frames of the 8 training conditions ever reach a farm. Each condition's
train slice is split into inner-train (first INNER_FRACTION, minus an EMBARGO-frame gap) and the search block (the
rest); X_train = inner-train, predict_inputs = every stride-1 C-frame window of the search block. Official val/test
and the held-out taxis condition are never on a grading host.

Isolation: the candidate runs in its own child process (grade.py -> child.py -> harness.py) with restricted builtins
and imports. The child gets the inputs only; the targets stay in the grading Ray task (the parent), which scores the
predictions the child writes back. Hosts must be TPU v6e (wall-clock training budget: scores depend on chip speed).

No imports beyond the standard library (client, farm Ray task and child all load it).
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

FAMILY = 'zapbench'
CONTRACT = 'zapbench-v1'
TTD_ENV = 'zapbench_forecast'
HERE = Path(__file__).resolve().parent
SEED_PROGRAM = HERE / 'seed_program.py'
PROMPT = HERE / 'prompt.md'
BASELINE = HERE / 'baseline.json'

# The stack the baselines were measured on (v6e, 12-21 pilot). Another stack needs a new baseline.json.
VENV_PYTHON = '3.10'
VENV_PACKAGES = ('jax[tpu]==0.4.38', 'jaxlib==0.4.38', 'libtpu==0.0.7', 'numpy==2.2.6', 'optax==0.2.5',
                 'flax==0.10.4', 'chex==0.1.90', 'ml-dtypes==0.7.0')   # = the 12-21 pilot venv (pip freeze)
LIBTPU_INDEX = 'https://storage.googleapis.com/jax-releases/libtpu_releases.html'
DEVICE_KIND = 'TPU v6 lite'          # the only chip type that grades (blockana 12-22: wall-clock budget)

# Data: ZAPBench release (google-research/zapbench b08d584e), official TRAIN frames only, staged in-region.
DATA_URI = 'gs://sk7524-tinker-tpu-us-east5/zapbench/v1'
DATA_FILES = ('train.npy', 'meta.json')
DATA_SHA256 = {'train.npy': '5ba05599f26498dfcbf2f43cdc64a58b012811e6d654d2c379fd894a166a3145',
               'meta.json': '0dce5ecdd53c19f32e9ec1c985a4b6a1f4f8f418bf44943567fff77b34b84670'}   # data.stage() 12-22
C, H = 4, 32                          # context frames, forecast horizon
INNER_FRACTION, EMBARGO = 0.78, 36    # search block = last 22% of each train slice, 36-frame gap before it
REPORT_STEPS = (1, 4, 8, 16, 32)      # horizons the child returns; frame 32 is the score
SCORE_STEP = 32

# Grading protocol.
SEED = 0                              # random_state passed to forecast()
TIME_BUDGET_S = 1200.0                # forecast() wall budget (compile, training and prediction all count)
OVERRUN_GRACE_S = 30.0                # forecast() may overrun the budget by this much (else 'timeout')
LOAD_SLACK_S = 300.0                  # venv start, jax init, input loading, writing predictions
GRADE_MARGIN_S = 900                  # client cap on top of the farm deadline (queueing, venv/data on a fresh host)
MAX_SOURCE_CHARS = 16_000

ADMISSION_TIMEOUT_S = 14400          # client: a grade may queue this long for a chip (deep step queues)
STEPS_TOLERANCE = 0.07                # readiness: the seed program's step count within +-7% of baseline.json's
LOG_CAP_BYTES = 200_000               # candidate print() output kept per grade (the rest is dropped)
LEAK_GUARD = os.environ.get('ZAPBENCH_LEAK_GUARD', '0') == '1'   # head/tail ratio guard (user decision pending)

# Reward (client side): reward = clip(0.5 + (seed-program frame-32 MAE - MAE) / REWARD_SCALE, 0.01, 1); failures 0.
# 0.008: the SimpleTES record level (0.0259 test) is ~ +0.0034 below the seed program -> reward ~0.92.
REWARD_SCALE = 0.008
IMPLAUSIBLE_MAE = 0.018               # frame-32 MAE below this is flagged (copying future frames scores ~0)

# Per-host state (venv, data, chip locks, logs). One ZAPBench farm per host.
STATE = Path(os.environ.get('ZAPBENCH_STATE') or Path.home() / '.cache' / 'zapbench')
# Host CPUs reserved for ZAPBench children, e.g. ZAPBENCH_CPUS=150-179 (blockana 12-22: a fixed core budget that the
# host's CPU grading families cannot starve; their boxes must exclude this range). Chip k's child is pinned to the k-th
# CHIP_CPUS-sized slice of it. Unset: no pinning.
CPU_RANGE = os.environ.get('ZAPBENCH_CPUS', '')
CHIP_CPUS = int(os.environ.get('ZAPBENCH_CHIP_CPUS', '6') or 0)

# Files whose bytes do not change how a candidate is graded on the farm (client side only).
CLIENT_ONLY = frozenset({'env.py', 'feedback.py', 'prompt.md'})


def family_files(root=HERE):
    root = Path(root)
    return sorted(p for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts
                  and (p.suffix in ('.py', '.sh') or p.name == 'baseline.json')
                  and p.relative_to(root).as_posix() not in CLIENT_ONLY)


def family_sha256(root=HERE):
    """Hash of everything a zapbench grade depends on: harness, child, Ray task, data prep, settings (incl. the data
    hashes), the seed program and its baseline.json. Not the client env/feedback/prompt."""
    root = Path(root)
    digest = hashlib.sha256()
    for path in family_files(root):
        digest.update(path.relative_to(root).as_posix().encode() + b'\0' + path.read_bytes() + b'\0')
    return digest.hexdigest()


def deadline_s():
    """Hard wall limit of one grade's child process."""
    return LOAD_SLACK_S + TIME_BUDGET_S + OVERRUN_GRACE_S


def venv_dir():
    identity = '\n'.join([VENV_PYTHON, *VENV_PACKAGES])
    return STATE / ('venv-' + hashlib.sha256(identity.encode()).hexdigest()[:8])


def data_dir():
    return STATE / ('data-' + hashlib.sha256(repr(sorted(DATA_SHA256.items())).encode()).hexdigest()[:8])


def chip_cpus(chip):
    """CPUs the chip's child is pinned to ([] = no pinning)."""
    if not CPU_RANGE or CHIP_CPUS <= 0:
        return []
    cpus = []
    for part in CPU_RANGE.split(','):
        a, _, b = part.partition('-')
        cpus += list(range(int(a), int(b or a) + 1))
    return cpus[chip * CHIP_CPUS:(chip + 1) * CHIP_CPUS]


def lock_path(chip):
    return STATE / 'run' / f'chip{chip}.lock'
