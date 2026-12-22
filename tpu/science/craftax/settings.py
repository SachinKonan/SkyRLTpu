"""The Craftax-Classic learner grading family (``craftax``): every setting in one place.

The LLM writes a whole model-free RL learner (init/actor_view/act/update, see prompt.md). A grade trains it from
scratch on SEEDS training seeds (vmapped, one TPU chip) for just under 1M environment steps per seed and scores it.
The farm side (grade.py -> child.py -> harness.py) runs each candidate in its own child process in a pinned jax venv
(VENV_PACKAGES) on one chip, with the Craftax speed patches (fast_render.py, perf_patches.py). The client side
(env.py) checks the source statically, computes reward and feedback from the raw result, and renders the prompt.

No imports beyond the standard library (client, farm Ray task and child all load it).
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

FAMILY = 'craftax'
CONTRACT = 'craftax-v1'
TTD_ENV = 'craftax_learner'
HERE = Path(__file__).resolve().parent
SEED_PROGRAM = HERE / 'seed_program.py'
PROMPT = HERE / 'prompt.md'
BASELINE = HERE / 'baseline.json'

# The stack the baseline was measured on (v6e, 2026-12-21). Another stack needs a new baseline.
VENV_PYTHON = '3.10'
VENV_PACKAGES = ('jax[tpu]==0.5.2', 'craftax==1.4.5', 'flax==0.10.4', 'optax==0.2.4', 'distrax==0.1.5',
                 'chex==0.1.89', 'numpy==2.2.3', 'gymnasium==1.1.1', 'gymnax==0.0.8')
LIBTPU_INDEX = 'https://storage.googleapis.com/jax-releases/libtpu_releases.html'

# Grading protocol.
POOL = 'search'                 # search seeds the LLM sees; 'val' / 'test' are only for offline finalist scoring
SEEDS = tuple(range(8))         # training seeds per grade (vmapped on one chip)
MAX_SEEDS = 16                  # offline re-scoring may ask for up to this many seeds in one grade
PERMUTE = True                  # per-seed private action-id and RGB permutation (anti hand-coding)
BASELINE_S_PER_SEED = 81.4      # seed program training seconds per seed at 8 seeds/chip (v6e)
RUN_CAP_FACTOR = 4.0            # candidate training time <= 4x baseline (stopped early if projected > 1.25x)
COMPILE_CAP_S = 600.0           # init + compile (cold, every candidate is new)
LOAD_SLACK_S = 300.0            # venv start, imports, validation tracing, env construction
GRADE_MARGIN_S = 600            # client cap on top of the farm deadline (queueing, venv build on a fresh host)

# Reward (client side, env.py). SCORE_METRIC: 'success' = mean achievement success % (immune to the lava
# health-penalty loophole; user decision pending) or 'return' = episode return / 22 x 100 (the published metric).
SCORE_METRIC = os.environ.get('CRAFTAX_SCORE_METRIC', 'success')
REWARD_SCALE = 20.0             # reward = clip(0.5 + (score - pooled baseline score) / REWARD_SCALE, 0.01, 1)

# Per-host state (venv, chip locks, logs). One Craftax farm per host.
STATE = Path(os.environ.get('CRAFTAX_STATE') or Path.home() / '.cache' / 'craftax')
CHIP_CPUS = int(os.environ.get('CRAFTAX_CHIP_CPUS', '0') or 0)   # >0: pin each grade's child to this many CPUs

# Files whose bytes do not change how a candidate is graded on the farm (client side only).
CLIENT_ONLY = frozenset({'env.py', 'feedback.py'})


def family_files(root=HERE):
    root = Path(root)
    return sorted(p for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts
                  and (p.suffix in ('.py', '.sh') or p.name == 'baseline.json')
                  and p.relative_to(root).as_posix() not in CLIENT_ONLY)


def family_sha256(root=HERE):
    """Hash of everything a craftax grade depends on: harness, speed patches, child, Ray task, settings, the seed
    program and its baseline.json (the readiness reference). Not the client env/feedback/prompt."""
    root = Path(root)
    digest = hashlib.sha256()
    for path in family_files(root):
        digest.update(path.relative_to(root).as_posix().encode() + b'\0' + path.read_bytes() + b'\0')
    return digest.hexdigest()


def run_cap_s(n_seeds):
    return RUN_CAP_FACTOR * BASELINE_S_PER_SEED * n_seeds


def deadline_s(n_seeds):
    """Hard wall limit of one grade's child process."""
    return LOAD_SLACK_S + COMPILE_CAP_S + 1.3 * run_cap_s(n_seeds)


def venv_dir():
    identity = '\n'.join([VENV_PYTHON, *VENV_PACKAGES])
    return STATE / ('venv-' + hashlib.sha256(identity.encode()).hexdigest()[:8])


def lock_path(chip):
    return STATE / 'run' / f'chip{chip}.lock'
