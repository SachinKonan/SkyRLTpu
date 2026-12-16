"""Run one MOMO block: `python -m tpu.momo.cli BLOCK_SPEC.json [--resume] [--dry-run] [--validate-only [--static]]`.

Run it with the frozen client's Python ($R/envs/client/bin/python), not the controller env (no chz / ttt_discover
deps there); see DESIGN.md "Launch layout" for the Ray session a circuit block must see.

Block spec (JSON; unknown keys are rejected):
{
  "block": "circuit-b1",                       # name, used in logs
  "problem": "circuit" | "erdos" | "ahc" | "kakeya" | "qubit" | "janestreet",
  "out_dir": "/path/out",                      # checkpoint.json, jobs.jsonl, pool_final.json, summary.json
  "budget": {"jobs": 78, "parents_per_job": 8, "children": 32},   # programs = jobs x parents x children
  "pending_cap": 1,                            # max jobs in flight per state
  "selection": {                               # model choice (tpu/momo/select.py TableSelector)
     "rule": "table",                          # "table" (Thompson over model x writer) | "uniform" (control arm)
     "home_prior": {"gemma": 0.22, "qwen": 0.16},   # REQUIRED: each model's own win rate, exploration steps 10-12
     "rho": 0.5, "k_own": 20, "k_off": 8},     # other-writer prior = rho x home rate; prior strengths
  or  "selection": {"rule": "tree_adapter_ts", # MOMO v7: per-PARENT Thompson over (tree, model, adapter) cells
     "home_prior": {...},                      # (select.TreeAdapterSelector, runner docstring "MOMO v7"); p0 per model
     "rho": 0.5, "k": 4, "gamma": 0.9,         # other-model factor, prior strength, fading of an updated cell
                                               # (optional "k_own" / "k_off": strength of a cell on a tree of the
                                               # adapter's own model / of any other cell; each defaults to k;
                                               # optional "off_prior": "model" = another model's adapter starts at
                                               # rho x its OWN model's home rate (v6), default "owner" = rho x the
                                               # tree owner's)
     "pool_share": 1.0},                       # weight of an adapter's evidence pooled over all trees (0 = none)
  "tree_schedule": {"warmup_steps": 3, "keep_value": 3, "keep_gain": 1,     # v7 only (optional; absent = merged
                    "phase_b_steps": 2, "parents_per_step": 16},            # pool from job 1): phases A / cut / B / C
  "commit": "group",                           # v7 without tree_schedule only (MOMO v8; default "job"): every parent
                                               # group commits as soon as it is graded (pool, selector, pending
                                               # mark), not when its job's last group is back; runner docstring
  "max_waiting_slots": 8,                      # commit "group" only: a job is drawn while fewer drawn parent slots
                                               # than this wait for room and waiting + running slots are below the
                                               # total capacity (sum of slots x parents_per_job) + this. There,
                                               # max_outstanding only bounds open job records (default 4 x slots)
                                               # and max_failures counts failure BURSTS (a model's in-flight slots
                                               # failing together with one error count once)
  "fill_idle": true,                           # commit "group" only (MOMO v8-fast, runner docstring; default false):
  "fill_idle_waiting_per_model": 32,           # per-model waiting quotas (int for every model or {model: int};
                                               # default slots x parents_per_job) replace max_waiting_slots; a pick
                                               # for a model at its quota is redrawn among the models below theirs
  "explore_every": 12,                         # commit "group" only (v8-fast; default 0 = off): every 12th job
                                               # expands the least-expanded trees' best states with each tree's OWN
                                               # adapter '<tree_id>-a12'
  "max_parents_per_adapter": 16,               # v7 only: parents in flight per adapter (default 2 x parents_per_job);
                                               # a model holds at most slots x parents_per_job. v7 refuses
                                               # max_waiting_per_model and max_block_seconds, and trains only with
                                               # train.mode v7 (below); max_outstanding
                                               # defaults to 40 (jobs wait for their slowest batch to commit)
  "seed": 0,                                   # selector RNG seed
  "eps": 0.001,                                # REQUIRED win margin on the VALUE scale = re-grade noise floor
                                               # (Erdos 1e-9; circuit ~1e-3 = 4e-3 cost at cost ~1)
  "max_outstanding": 16, "max_waiting_per_model": 1, "checkpoint_every": 4, "max_failures": 50,
  "job_timeout_seconds": 10800,                # one job; a hung job is cancelled and refunded (0 = no limit)
  "failure_backoff_seconds": 30,               # a model's wait after a failure, doubling per further failure (max 30 min)
  "max_identical_failures": 8,                 # stop after this many consecutive identical failures of one model
  "grading_model": "gemma",                    # farm model whose client_env supplies the process-wide routing
                                               # (Ray cluster, grading URL + journal); default: first farm model
  "trees":    [{"tree_id": "circuit-gemma-s1", "owner": "gemma", "path": ".../puct_sampler_step_000012.json"}],
  "models": {                                  # one entry per model tag used by adapters
     "gemma":    {"kind": "farm", "slots": 4, "client_env": ".../ingress-client-env.json", "overrides": {}},
     "muse":     {"kind": "farm", "slots": 6, "client_env": ".../ingress-client-env.json",
                  "ingress": "model",          # ONE model-level ingress for all of muse's adapters (local_notrain
                                               # --driver ingress --adapter-tars; farms with inference.max_loras >=
                                               # their number): every leased farm holds them all, requests name
                                               # their adapter and the ingress balances them over its farms. Draws
                                               # are unchanged. Default "adapter": one ingress per adapter (below).
                  "ingress_ready": ".../runs/<model ingress run>/ingress-ready.json",   # or "ingress_url"
                  "max_parents_per_adapter": 48},   # optional, v7: this model's adapters' cap (default: the model's
                                               # slots x parents_per_job, i.e. only the model cap binds)
     "inkling":  {"kind": "tinker", "slots": 4, "shim_url": "http://127.0.0.1:8791"}
  },
  "adapters": [
     {"name": "gemma-s1-a12", "model": "gemma", "tar": ".../circuit-gemma-s1-a12.tar",
      "ingress_ready": ".../runs/<ingress run>/ingress-ready.json"}       # or "ingress_url": "http://127.0.0.1:PORT"
     {"name": "muse-s1-a12", "model": "muse", "tar": ".../muse-s1-a12.tar"}   # model-level ingress: no ingress key
     {"name": "mini-s1-a12", "model": "inkling", "sampler_path": "tinker://...", "key_name": "TAI"}
  ],
  "train": {"every_jobs": 4,                   # MOMO-train (optional; absent = frozen MOMO as above): each trainable
            "frozen": false}                   # model updates after every_jobs of ITS OWN jobs (runner docstring);
                                               # true (or --frozen-control): same schedule, updates skipped
  or  "train": {"mode": "v6",                  # MOMO-train v6 (runner docstring): v2 dispatch, per-model async updates
            "groups_per_update": 16,           # G trained groups (TPU) / spread groups (Inkling) per update
            "inflight_fb": 2,                  # TPU: forward_backwards in flight on the trainer
            "update_timeout_seconds": 7200}    # every_jobs / frozen / pause_* and top-level max_block_seconds refused
}
MOMO-train model kinds (exactly one adapter each: {"name", "model"}, plus "sampler_path" + "key_name" for tinker):
  "gemma": {"kind": "farm_train", "slots": 4, "client_env": ".../client-env.json",   # rollout settings as for farm
            "trainer_url": "http://127.0.0.1:PORT",      # the model's trainer (Tinker API); its ingress serves farms
            "ingress_url": "...",                        # optional, borrowing phases (default trainer_url)
            "state_path": "<step-12 training state>",    # opaque trainer path, loaded WITH the optimizer
            "learning_rate": 4e-5, "loss_fn": "importance_sampling",
            "adv_estimator": "piecewise_valid_entropic_centered_adaptive", "adv_estimator_beta": 2.0,
            "kl_penalty_coef": 0.0, "lora_rank": 32, "train_max_seq": 22528, "start_step": 12}
  "inkling": {"kind": "tinker", ..., "train_url": "http://127.0.0.1:PORT"}   # shim /train; makes Inkling trainable
MOMO v7-train (selection.rule tree_adapter_ts + "train": {"mode": "v7"}; runner docstring "MOMO v7-train"): EVERY
adapter of a trainable model trains, on its own groups.
  "train": {"mode": "v7", "update_groups": 16,     # an adapter updates after this many of ITS OWN groups (try 8)
            "inflight_fb": 2, "drain_timeout_seconds": 1800, "update_timeout_seconds": 7200}
  "gemma": {"kind": "farm_train", "slots": 4,
            "client_env": ".../ingress-client-env.json",   # routing + rollout settings, as the v7 "farm" kind
            "train_client_env": ".../momo-train-...-client-env.json",   # optional: the trained run's client env; only
                                                           # its estimator / trainer keys (TRAIN_OVERLAY_KEYS) are
                                                           # laid over client_env
            "trainer_url": "http://HOST:24802",            # ONE multi-adapter trainer for all the model's adapters
                                                           # (TUNIX_SAMPLER_PUBLISH=export, TUNIX_MAX_RESIDENT_MODELS)
            "import_base_model": "...",                    # optional: the trainer's base_model (default: the HF id)
            "learning_rate": 4e-5, "backup_db": "gs://.../tinker-backup.db", ...}   # trainer settings as above; no
                                                           # state_path / ingress_url here (they are per adapter)
  adapters of a farm_train model: the "farm" keys (tar + ingress_ready | ingress_url: the adapter's own frozen
  ingress, where each new version is uploaded) plus its step-12 TRAINING state, exactly one of
      "import": {"model_id": "model_6ad1b3a2", "checkpoint_id": "000012",    # the seed run's state, registered on
                 "archive_uri": "gs://.../checkpoints/model_6ad1b3a2/000012.tar.gz",   # the trainer (import_checkpoint)
                 "lora_seed": 0}
      "state_path": "tinker://model_x/weights/000012"      # a state the trainer already knows
  "inkling": {"kind": "tinker", "slots": 4, "shim_url": "...", "train_url": "..."}   # train_url: a multi-adapter shim;
  an Inkling adapter may carry its own "train_url" (one single-adapter shim per adapter). A trainable adapter is
  SAMPLED through its train shim too (the shim streams each graded group into the gradient), unless the adapter
  names its own "shim_url"; models.inkling.shim_url then serves nothing. Shim API:
  rq4-local/nextgen/SHIM_MULTIADAPTER_TRAIN_API.md.
Estimator parameters ttt_discover reads from os.environ (TTD_ADV_PIECEWISE_RHO / _INVALID_REWARD,
TTD_REJECT_TRUNCATED) come from the client environments like every process-wide key.
Model tags must match the trees' writer tags (the snapshots' `origin`: gemma, qwen, muse, inkling).
A farm model's rollout settings (HF model, renderer, env class, budgets, answer family, timeouts) are read from the
client environment an ingress-only runner writes (local_notrain --driver ingress -> ingress-client-env.json), so they
are exactly the freeze runs'; `overrides` may replace individual ModelSpec fields.

Process environment (applied to os.environ before any env is built; see process_environment): env.step, the
completers and the grading transport read their settings from os.environ, process-wide. So every key of the farm
models' client environments must agree across models, except
  - per-model keys MOMO handles itself: TTD_ENSEMBLE_MODELS and TTD_M0_* (read into each model's ModelSpec) and
    TTD_ANSWER_MODEL_FAMILY (switched per env.step, backends.answer_family_env);
  - routing keys naming one ingress run (RAY_ADDRESS/NAMESPACE/AUTH_*, SKYRL_GRADING_URL/EVENTS/JOURNAL, SKYRL_RUN_ID,
    EXPERIMENT_NAME, TTD_RUN_DIR, TTD_SICK_MARKER): taken from `grading_model`'s client_env only. ALL grading of the
    block (every model) therefore goes through that one ingress: its Ray cluster, its /skyrl/v1/grading/farms
    directory (farms IT leases) and its journal; with SKYRL_OPEN_GRADING=1 (the tvg profiles) also open farms from
    the registry. If that ingress restarts, grading stalls until it is back: stop MOMO (SIGTERM) and --resume.
  - dropped: per-ingress sampling endpoints and trainer urls (SKYRL_BORROWING_URL, TTD_FROZEN_BASE_URL,
    TTD_FROZEN_ADAPTER_TAR, TINKER_BASE_URL, TTD_M0_BASE_URL, SKYRL_BORROWING_BASE_MODEL) and PYTHONPATH: MOMO opens
    each adapter's phases on that adapter's own ingress (tpu.momo.ingress).
Client-env values replace ambient ones (logged by name); out_dir/process-env.json lists the keys (no values).
Erdos: SKYRL_GRADER_HASH_FILES must come from the profile's client_env (local_notrain drops ambient SKYRL_*); a
warning is printed when it is absent.

--dry-run replaces every expander with a deterministic fake (no network): an end-to-end check of the spec, the pool,
the selector and the output files on CPU. --validate-only checks the spec (keys, files, budget, that every adapter
model is a writer tag of the merged trees, and that the client environments agree) and exits; add --static to skip
the files that exist only while the ingress runners are up (models.*.client_env, adapters[].ingress_ready), e.g. to
check a spec before launching them. A real run also checks every ingress is alive: the ready file's pid runs and the
ingress at its url answers /status with the ready file's instance.
--resume continues from out_dir/checkpoint.json; jobs.jsonl rows written after that checkpoint (jobs whose results
the checkpoint does not hold) are moved to jobs.orphaned.jsonl, so jobs.jsonl always matches the pool.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import random
import signal
import sys
import time
from pathlib import Path

from .pool import ChildResult, ParentResult, Pool, TreeSource, atomic_write_json
from .runner import Expander, MomoRunner, RunConfig
from .select import Adapter, TableSelector, TreeAdapterSelector

logger = logging.getLogger('tpu.momo.cli')

TOP_KEYS = {'block', 'problem', 'out_dir', 'budget', 'pending_cap', 'selection', 'seed', 'eps', 'max_outstanding',
            'max_waiting_per_model', 'max_block_seconds', 'health',
            'checkpoint_every', 'max_failures', 'job_timeout_seconds', 'failure_backoff_seconds',
            'max_identical_failures', 'grading_model', 'trees', 'models', 'adapters', 'train', 'tree_schedule',
            'max_parents_per_adapter', 'commit', 'max_waiting_slots', 'fill_idle', 'fill_idle_waiting_per_model', 'fill_idle_no_redirect',
            'explore_every', 'tree_quota'}
REQUIRED_TOP = {'problem', 'out_dir', 'budget', 'trees', 'models', 'adapters', 'selection', 'eps'}
SELECTION_KEYS = {'rule', 'home_prior', 'rho', 'k_own', 'k_off'}
SELECTION_KEYS_V7 = {'rule', 'home_prior', 'rho', 'k', 'k_own', 'k_off', 'gamma', 'pool_share', 'off_prior'}
TREE_SCHEDULE_KEYS = {'warmup_steps', 'keep_value', 'keep_gain', 'phase_b_steps', 'parents_per_step'}
BUDGET_KEYS = {'jobs', 'parents_per_job', 'children'}
TREE_KEYS = {'tree_id', 'owner', 'path'}
TRAIN_SETTING_KEYS = {'trainer_url', 'ingress_url', 'state_path', 'learning_rate', 'loss_fn', 'adv_estimator',
                      'adv_estimator_beta', 'kl_penalty_coef', 'lora_rank', 'train_max_seq', 'start_step',
                      'backup_db', 'writeback_timeout'}
MODEL_KEYS = {'farm': {'kind', 'slots', 'client_env', 'overrides', 'ingress', 'ingress_ready', 'ingress_url',
                       'max_parents_per_adapter'}, 'tinker': {'kind', 'slots', 'shim_url', 'train_url'},
              'farm_train': {'kind', 'slots', 'client_env', 'overrides'} | TRAIN_SETTING_KEYS}
ADAPTER_KEYS = {'farm': {'name', 'model', 'tar', 'ingress_ready', 'ingress_url'},
                'tinker': {'name', 'model', 'sampler_path', 'key_name'},
                'farm_train': {'name', 'model'}}
# MOMO v7-train: every adapter of a trainable model is a training unit (module docstring)
V7T_MODEL_KEYS = {'farm_train': (MODEL_KEYS['farm_train'] - {'state_path', 'ingress_url'})
                  | {'train_client_env', 'import_base_model'}
                  # the model-level ingress keys of a 'farm' model (ingress_url here = the MODEL ingress)
                  | {'ingress', 'ingress_ready', 'ingress_url', 'max_parents_per_adapter'}}
V7T_ADAPTER_KEYS = {'farm_train': ADAPTER_KEYS['farm'] | {'state_path', 'import'},
                    'tinker': ADAPTER_KEYS['tinker'] | {'shim_url', 'train_url'}}
IMPORT_KEYS = {'model_id', 'checkpoint_id', 'archive_uri', 'lora_seed', 'lora_alpha'}
V7_TRAIN_KEYS = {'mode', 'update_groups', 'inflight_fb', 'update_timeout_seconds', 'drain_timeout_seconds'}
# keys of a v7-train farm model's train_client_env laid over its client_env (estimator + trainer settings only;
# routing, rollout budgets and everything else stay the ingress run's)
TRAIN_OVERLAY_KEYS = ('TTD_REJECT_TRUNCATED', 'TTD_ADV_ESTIMATOR', 'TTD_ADV_ESTIMATOR_BETA', 'TTD_ADV_PIECEWISE_RHO',
                      'TTD_ADV_PIECEWISE_ALPHA', 'TTD_ADV_PIECEWISE_INVALID_REWARD', 'TTD_SAMPLING_PROGRESS_TIMEOUT',
                      'LEARNING_RATE', 'LOSS_FN', 'KL_PENALTY_COEF', 'LORA_RANK', 'TTD_TRAIN_MAX_SEQ')
FARM_KINDS = ('farm', 'farm_train')          # rollouts + grading in this process (client_env, ModelSpec)
TRAIN_KEYS = {'every_jobs', 'frozen', 'update_timeout_seconds', 'pause_on_update', 'pause_deadline_seconds', 'mode',
              'groups_per_update', 'inflight_fb', 'dispatch_fallback_seconds', 'drain_timeout_seconds'}
V6_ONLY_KEYS = {'groups_per_update', 'inflight_fb', 'dispatch_fallback_seconds', 'drain_timeout_seconds'}
V6_REFUSED_KEYS = {'every_jobs', 'frozen', 'pause_on_update', 'pause_deadline_seconds'}   # legacy-mode settings
HEALTH_KEYS = {'zero_valid_jobs', 'window_jobs', 'min_valid_rate'}
PROBLEM_ENV = {'circuit': 'science_placement', 'erdos': 'erdos_min_overlap', 'ahc': 'science_ahc',
               'kakeya': 'kakeya_thin_triangles', 'qubit': 'science_routing',
               'janestreet': 'janestreet_online_update'}
# Problems whose env keeps the start rules as parents for the whole run (env_type.puct_roots_eligible; Jane Street v4
# tree loop): their pool is built with Pool(roots_eligible=True). build() checks the env class agrees.
ROOTS_ELIGIBLE_PROBLEMS = frozenset({'janestreet'})

# TTD_ENV -> (module, class): the same map as tpu/run_ttd_ensemble.py for the problems MOMO runs.
ENV_CLASSES = {
    'erdos_min_overlap': ('examples.erdos_min_overlap.env', 'ErdosMinOverlapEnv'),
    'ac_inequalities': ('examples.ac_inequalities.env', 'AutoCorrInequalityEnv'),
    'science_placement': ('tpu.science.training_env', 'PlacementTrainingEnv'),
    'science_routing': ('tpu.science.training_env', 'RoutingTrainingEnv'),
    'science_ahc': ('tpu.science.training_env', 'AHCTrainingEnv'),
    'kakeya_thin_triangles': ('tpu.science.kakeya_env', 'KakeyaEnv'),
    # Jane Street v4 tree loop (SkyRL agent/js-v4; TTD_JS_LOOP=tree must be set before the module is imported:
    # process_environment requires it in the client env and apply_process_environment sets it before prepare())
    'janestreet_online_update': ('tpu.science.janestreet.env', 'JaneStreetEnv'),
}


class SpecError(ValueError):
    pass


def _pos_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


def _check_keys(obj, allowed, required, where):
    if not isinstance(obj, dict):
        raise SpecError(f'{where}: expected an object')
    unknown = set(obj) - allowed
    if unknown:
        raise SpecError(f'{where}: unknown keys {sorted(unknown)}')
    missing = required - set(obj)
    if missing:
        raise SpecError(f'{where}: missing keys {sorted(missing)}')


def _no_tbd(value, where):
    if isinstance(value, str) and ('TBD' in value or not value.strip()):
        raise SpecError(f'{where}: not filled in ({value!r})')


def v7_train(spec: dict) -> bool:
    return (isinstance(spec.get('selection'), dict) and spec['selection'].get('rule') == 'tree_adapter_ts'
            and isinstance(spec.get('train'), dict) and spec['train'].get('mode') == 'v7')


def trainable_models(spec: dict) -> list[str]:
    """Models with a trainer: farm_train, or tinker with a train_url (v7-train: also on its adapters)."""
    per_adapter = {a.get('model') for a in spec['adapters'] if isinstance(a, dict) and a.get('train_url')} \
        if v7_train(spec) else set()
    return sorted(m for m, mc in spec['models'].items()
                  if mc['kind'] == 'farm_train' or (mc['kind'] == 'tinker' and (mc.get('train_url') or m in per_adapter)))


def tinker_urls(spec: dict, a: dict) -> tuple[str, str | None]:
    """v7-train: (sample url, train url) of one Inkling adapter. A trainable adapter is sampled through the shim that
    trains it (the shim streams each graded group to its training client)."""
    mc = spec['models'][a['model']]
    train = a.get('train_url') or mc.get('train_url')
    return a.get('shim_url') or train or mc['shim_url'], train


def _number(v, where, *, positive=True):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 \
            or (positive and v == 0):
        raise SpecError(f'{where} must be a finite {"positive" if positive else "non-negative"} number')


def _check_train_v7(spec: dict, trainable: list[str]) -> None:
    """train.mode v7: every adapter of a trainable model is a training unit."""
    t = spec['train']
    _check_keys(t, V7_TRAIN_KEYS, set(), 'train (mode v7)')
    for k in ('update_groups', 'inflight_fb'):
        if k in t and not _pos_int(t[k]):
            raise SpecError(f'train.{k} must be a positive integer')
    for k in ('update_timeout_seconds', 'drain_timeout_seconds'):
        if k in t:
            _number(t[k], f'train.{k}', positive=k == 'update_timeout_seconds')
    if not trainable:
        raise SpecError('train.mode v7 but no model is trainable (farm_train / train_url)')
    for m in trainable:
        mc = spec['models'][m]
        mine = [(i, a) for i, a in enumerate(spec['adapters']) if a['model'] == m]
        if mc['kind'] == 'farm_train':
            _check_farm_train_settings(m, mc)
            for k in ('train_client_env', 'import_base_model'):
                if k in mc:
                    _no_tbd(mc[k], f'models.{m}.{k}')
            for i, a in mine:
                if ('state_path' in a) == ('import' in a):
                    raise SpecError(f'adapters[{i}]: give exactly one of state_path / import (its step-12 training '
                                    f'state on the trainer of {m})')
                if 'state_path' in a:
                    _no_tbd(a['state_path'], f'adapters[{i}].state_path')
                    continue
                _check_keys(a['import'], IMPORT_KEYS, {'model_id', 'checkpoint_id'}, f'adapters[{i}].import')
                for k in ('model_id', 'checkpoint_id', 'archive_uri'):
                    if k in a['import']:
                        _no_tbd(a['import'][k], f'adapters[{i}].import.{k}')
                if 'lora_seed' in a['import'] and (not isinstance(a['import']['lora_seed'], int)
                                                   or isinstance(a['import']['lora_seed'], bool)):
                    raise SpecError(f'adapters[{i}].import.lora_seed must be an integer')
        else:
            for i, a in mine:
                sample, train = tinker_urls(spec, a)
                if not train:
                    raise SpecError(f'adapters[{i}]: model {m} trains, so every adapter of it needs a train_url '
                                    f'(its own or models.{m}.train_url)')
                _no_tbd(train, f'adapters[{i}] train_url')
                _no_tbd(sample, f'adapters[{i}] shim_url')


def _check_farm_train_settings(m: str, mc: dict) -> None:
    _number(mc['learning_rate'], f'models.{m}.learning_rate')
    for k in ('adv_estimator_beta', 'kl_penalty_coef'):
        if k in mc:
            _number(mc[k], f'models.{m}.{k}', positive=False)
    for k in ('lora_rank', 'train_max_seq', 'start_step'):
        if k in mc and not _pos_int(mc[k]):
            raise SpecError(f'models.{m}.{k} must be a positive integer')
    if 'writeback_timeout' in mc:
        _number(mc['writeback_timeout'], f'models.{m}.writeback_timeout')
    if not (isinstance(mc['backup_db'], str) and mc['backup_db'].startswith('gs://')
            and mc['backup_db'].endswith('/tinker-backup.db')):
        raise SpecError(f'models.{m}.backup_db must be gs://.../<run>/tinker-backup.db (the trainer DB backup)')
    for k in ('trainer_url', 'state_path', 'ingress_url', 'loss_fn', 'adv_estimator'):
        if k in mc:
            if not isinstance(mc[k], str):
                raise SpecError(f'models.{m}.{k} must be a string')
            _no_tbd(mc[k], f'models.{m}.{k}')


def _check_train(spec: dict, v7: bool = False) -> None:
    trainable = trainable_models(spec)
    if 'train' not in spec:
        if trainable:
            raise SpecError(f'models {trainable} are trainable (farm_train / train_url) but the spec has no train block')
        return
    t = spec['train']
    if not isinstance(t, dict):
        raise SpecError('train: expected an object')
    mode = t.get('mode', 'v3')
    if mode not in ('v3', 'v6', 'v7'):
        raise SpecError(f"train.mode must be 'v3' (legacy), 'v6' or 'v7', got {mode!r}")
    if mode == 'v7':
        if not v7:
            raise SpecError("train.mode 'v7' needs selection.rule 'tree_adapter_ts'")
        return _check_train_v7(spec, trainable)
    if mode == 'v6':
        _check_keys(t, TRAIN_KEYS - V6_REFUSED_KEYS, set(), 'train (mode v6)')
        for k in V6_ONLY_KEYS:
            if k in t and not _pos_int(t[k]):
                raise SpecError(f'train.{k} must be a positive integer')
        if 'max_block_seconds' in spec:
            raise SpecError('max_block_seconds has no effect in train.mode v6 (v2 dispatch): remove it')
    else:
        _check_keys(t, TRAIN_KEYS - V6_ONLY_KEYS, {'every_jobs'}, 'train')
        if not _pos_int(t['every_jobs']):
            raise SpecError('train.every_jobs must be a positive integer')
    if 'update_timeout_seconds' in t:
        _number(t['update_timeout_seconds'], 'train.update_timeout_seconds')
    if 'frozen' in t and not isinstance(t['frozen'], bool):
        raise SpecError('train.frozen must be true or false')
    if 'pause_on_update' in t and not isinstance(t['pause_on_update'], bool):
        raise SpecError('train.pause_on_update must be true or false')
    if 'pause_deadline_seconds' in t:
        _number(t['pause_deadline_seconds'], 'train.pause_deadline_seconds')
        if not t.get('pause_on_update'):
            raise SpecError('train.pause_deadline_seconds needs train.pause_on_update: true')
    for m in trainable:
        n = sum(1 for a in spec['adapters'] if a['model'] == m)
        if n != 1:
            raise SpecError(f'trainable model {m} needs exactly one adapter, got {n}')
        mc = spec['models'][m]
        if mc['kind'] == 'farm_train':
            _check_farm_train_settings(m, mc)
        else:
            _no_tbd(mc['train_url'], f'models.{m}.train_url')


def load_spec(path: str, *, runtime_files: bool = True) -> dict:
    """Parse and strictly check a block spec. runtime_files=False skips the files the ingress runners write."""
    spec = json.loads(Path(path).read_text())
    _check_keys(spec, TOP_KEYS, REQUIRED_TOP, 'spec')
    if spec['problem'] not in PROBLEM_ENV:
        raise SpecError(f"problem must be one of {sorted(PROBLEM_ENV)}, got {spec['problem']!r}")
    _check_keys(spec['budget'], BUDGET_KEYS, {'jobs'}, 'budget')
    b = spec['budget']
    for k in ('jobs', 'parents_per_job', 'children'):
        if k in b and not _pos_int(b[k]):
            raise SpecError(f'budget.{k} must be a positive integer')
    for k in ('trees', 'adapters'):
        if not isinstance(spec[k], list) or not spec[k]:
            raise SpecError(f'{k}: expected a non-empty list')
    if not isinstance(spec['models'], dict) or not spec['models']:
        raise SpecError('models: expected a non-empty object')
    for k in ('pending_cap', 'max_outstanding', 'checkpoint_every', 'max_failures', 'max_identical_failures',
              'max_waiting_slots'):
        if k in spec and not _pos_int(spec[k]):
            raise SpecError(f'{k} must be a positive integer')
    if 'tree_quota' in spec:
        tq, ids = spec['tree_quota'], {t['tree_id'] for t in spec['trees']}
        per_job = spec['budget'].get('parents_per_job', 8) if isinstance(spec.get('budget'), dict) else 8
        if (not isinstance(tq, dict) or not tq or any(t not in ids or not _pos_int(q) for t, q in tq.items())
                or sum(tq.values()) > per_job):
            raise SpecError(f'tree_quota must map tree ids of trees to positive slot counts summing to at most '
                            f'parents_per_job ({per_job}); got {tq!r}')
    if 'max_waiting_per_model' in spec and (not isinstance(spec['max_waiting_per_model'], int)
                                            or isinstance(spec['max_waiting_per_model'], bool)
                                            or spec['max_waiting_per_model'] < 0):
        raise SpecError('max_waiting_per_model must be a non-negative integer (0 = no limit)')
    if 'max_block_seconds' in spec:
        _number(spec['max_block_seconds'], 'max_block_seconds', positive=False)
    if 'health' in spec:
        h = spec['health']
        if not isinstance(h, dict):
            raise SpecError('health: expected an object')
        _check_keys(h, HEALTH_KEYS, set(), 'health')
        for k, lo in (('zero_valid_jobs', 0), ('window_jobs', 1)):
            if k in h and (not isinstance(h[k], int) or isinstance(h[k], bool) or h[k] < lo):
                raise SpecError(f'health.{k} must be an integer >= {lo}')
        mv = h.get('min_valid_rate', {})
        if not isinstance(mv, dict) or not all(m in spec['models'] and isinstance(v, (int, float))
                                               and not isinstance(v, bool) and 0 <= v <= 1 for m, v in mv.items()):
            raise SpecError('health.min_valid_rate: expected {model: rate in [0, 1]} for models of the spec')
    if isinstance(spec['eps'], bool) or not isinstance(spec['eps'], (int, float)) or not math.isfinite(spec['eps']) \
            or spec['eps'] <= 0:
        raise SpecError('eps must be > 0: the re-grade noise floor on the value scale (circuit ~1e-3, Erdos 1e-9)')
    sel = spec['selection']
    if not isinstance(sel, dict):
        raise SpecError('selection: expected an object')
    v7 = sel.get('rule') == 'tree_adapter_ts'
    v7t = v7_train(spec)
    _check_keys(sel, SELECTION_KEYS_V7 if v7 else SELECTION_KEYS, {'home_prior'},
                'selection (rule tree_adapter_ts)' if v7 else 'selection')
    if sel.get('rule', 'table') not in ('table', 'uniform', 'tree_adapter_ts'):
        raise SpecError("selection.rule must be 'table', 'uniform' or 'tree_adapter_ts'")
    hp = sel['home_prior']
    if not isinstance(hp, dict) or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and 0 < v < 1
                                           for v in hp.values()):
        raise SpecError('selection.home_prior: expected {model: rate in (0, 1)}')
    for k in ('rho', 'k_own', 'k_off', 'k', 'gamma'):
        if k in sel and (isinstance(sel[k], bool) or not isinstance(sel[k], (int, float)) or not math.isfinite(sel[k])
                         or sel[k] <= 0):
            raise SpecError(f'selection.{k} must be a finite positive number')
    if sel.get('off_prior', 'owner') not in ('owner', 'model'):
        raise SpecError("selection.off_prior must be 'owner' (another model's adapter starts at rho x the TREE "
                        "owner's home rate; v7) or 'model' (rho x its OWN model's home rate; v6, MOMO v8)")
    if v7 and 'k' in sel and 'k_own' in sel and 'k_off' in sel:
        raise SpecError('selection: give k, or k_own and k_off (k is the default of a missing one), not all three')
    if sel.get('rho', 0.5) > 1:
        raise SpecError('selection.rho must be <= 1')
    if sel.get('gamma', 0.9) > 1:
        raise SpecError('selection.gamma must be <= 1')
    if 'pool_share' in sel:
        _number(sel['pool_share'], 'selection.pool_share', positive=False)
        if sel['pool_share'] > 1:
            raise SpecError('selection.pool_share must be in [0, 1]')
    for k in ('job_timeout_seconds', 'failure_backoff_seconds'):
        if k in spec and (isinstance(spec[k], bool) or not isinstance(spec[k], (int, float)) or spec[k] < 0):
            raise SpecError(f'{k} must be a non-negative number')
    ids, owners = set(), set()
    for i, t in enumerate(spec['trees']):
        _check_keys(t, TREE_KEYS, TREE_KEYS, f'trees[{i}]')
        if t['tree_id'] in ids:
            raise SpecError(f"trees[{i}]: duplicate tree_id {t['tree_id']}")
        ids.add(t['tree_id'])
        owners.add(t['owner'])
        if not Path(t['path']).is_file():
            raise SpecError(f"trees[{i}]: missing file {t['path']}")
    for m, mc in spec['models'].items():
        kind = mc.get('kind') if isinstance(mc, dict) else None
        if kind not in MODEL_KEYS:
            raise SpecError(f'models.{m}: kind must be farm, farm_train or tinker')
        need = {'kind', 'slots'} | ({'client_env'} if kind in FARM_KINDS else {'shim_url'})
        if kind == 'farm_train':
            need |= {'trainer_url', 'learning_rate', 'backup_db'} | (set() if v7t else {'state_path'})
        _check_keys(mc, (V7T_MODEL_KEYS if v7t else {}).get(kind, MODEL_KEYS[kind]), need, f'models.{m}')
        if not _pos_int(mc['slots']):
            raise SpecError(f'models.{m}.slots must be a positive integer')
        if kind in FARM_KINDS:
            _no_tbd(mc['client_env'], f'models.{m}.client_env')
            if runtime_files and not Path(mc['client_env']).is_file():
                raise SpecError(f"models.{m}: missing client_env {mc['client_env']}")
            if 'overrides' in mc and not isinstance(mc['overrides'], dict):
                raise SpecError(f'models.{m}.overrides must be an object')
            if mc.get('ingress', 'adapter') not in ('adapter', 'model'):
                raise SpecError(f"models.{m}.ingress must be 'adapter' (one ingress per adapter) or 'model'")
            if model_ingress(mc):
                if ('ingress_ready' in mc) == ('ingress_url' in mc):
                    raise SpecError(f"models.{m}: ingress 'model' needs exactly one of ingress_ready / ingress_url")
                _no_tbd(mc.get('ingress_ready') or mc.get('ingress_url'), f'models.{m} ingress')
                if runtime_files and 'ingress_ready' in mc and not Path(mc['ingress_ready']).is_file():
                    raise SpecError(f"models.{m}: missing ingress_ready {mc['ingress_ready']} (model ingress not up?)")
                if 'max_parents_per_adapter' in mc and not _pos_int(mc['max_parents_per_adapter']):
                    raise SpecError(f'models.{m}.max_parents_per_adapter must be a positive integer')
            elif kind == 'farm' or v7t:    # (a legacy farm_train model's ingress_url is its trainer's ingress)
                for k in ('ingress_ready', 'ingress_url', 'max_parents_per_adapter'):
                    if k in mc:
                        raise SpecError(f"models.{m}.{k} needs models.{m}.ingress 'model'")
        else:
            _no_tbd(mc['shim_url'], f'models.{m}.shim_url')
    names = set()
    for i, a in enumerate(spec['adapters']):
        m = a.get('model') if isinstance(a, dict) else None
        if m not in spec['models']:
            raise SpecError(f'adapters[{i}]: model {m!r} has no models entry')
        kind = spec['models'][m]['kind']
        need = {'name', 'model'} | {'farm': {'tar'}, 'tinker': {'sampler_path', 'key_name'},
                                    'farm_train': {'tar'} if v7t else set()}[kind]
        _check_keys(a, (V7T_ADAPTER_KEYS if v7t else {}).get(kind, ADAPTER_KEYS[kind]), need, f'adapters[{i}]')
        if a['name'] in names:
            raise SpecError(f"adapters[{i}]: duplicate name {a['name']}")
        names.add(a['name'])
        if model_ingress(spec['models'][m]) and (kind == 'farm' or v7t):
            if not Path(a['tar']).is_file():
                raise SpecError(f"adapters[{i}]: missing adapter tar {a['tar']}")
            if 'ingress_ready' in a or 'ingress_url' in a:
                raise SpecError(f"adapters[{i}]: model {m} has a model-level ingress (models.{m}.ingress 'model'); "
                                'remove the adapter\'s ingress_ready / ingress_url')
        elif kind == 'farm' or (kind == 'farm_train' and v7t):   # (v7-train: each adapter keeps its own ingress)
            if not Path(a['tar']).is_file():
                raise SpecError(f"adapters[{i}]: missing adapter tar {a['tar']}")
            if ('ingress_ready' in a) == ('ingress_url' in a):
                raise SpecError(f'adapters[{i}]: give exactly one of ingress_ready / ingress_url')
            _no_tbd(a.get('ingress_ready') or a.get('ingress_url'), f'adapters[{i}] ingress')
            if runtime_files and 'ingress_ready' in a and not Path(a['ingress_ready']).is_file():
                raise SpecError(f"adapters[{i}]: missing ingress_ready {a['ingress_ready']} (ingress runner not up?)")
        elif kind == 'tinker':
            _no_tbd(a['sampler_path'], f'adapters[{i}].sampler_path')
            _no_tbd(a['key_name'], f'adapters[{i}].key_name')
    unused = set(spec['models']) - {a['model'] for a in spec['adapters']}
    if unused:
        raise SpecError(f'models without adapters: {sorted(unused)}')
    no_prior = sorted(set(spec['models']) - set(spec['selection']['home_prior']))
    if no_prior:
        raise SpecError(f'selection.home_prior has no rate for models {no_prior}')
    extra = sorted(set(spec['selection']['home_prior']) - set(spec['models']))
    if extra:
        raise SpecError(f'selection.home_prior names models not in the spec: {extra} (misspelled?)')
    if 'grading_model' in spec and spec['models'].get(spec['grading_model'], {}).get('kind') not in FARM_KINDS:
        raise SpecError(f"grading_model {spec['grading_model']!r} is not a farm model")
    _check_train(spec, v7)
    _check_v7(spec, v7)
    return spec


def model_ingress(mc: dict) -> bool:
    """A farm model served by ONE model-level ingress for all its adapters (models.<m>.ingress 'model'): a frozen
    'farm' model, or a v7-train 'farm_train' model (each trained version replaces its adapter's slot there)."""
    return mc.get('kind') in FARM_KINDS and mc.get('ingress', 'adapter') == 'model'


def adapter_caps(spec: dict) -> dict[str, int]:
    """v7 per-adapter caps that differ from the spec-wide max_parents_per_adapter: the adapters of a model-level
    ingress (any of its farms serves any of them) default to the model's whole slots x parents_per_job."""
    ppj = spec['budget'].get('parents_per_job', 8)
    return {a['name']: spec['models'][a['model']].get('max_parents_per_adapter', spec['models'][a['model']]['slots'] * ppj)
            for a in spec['adapters'] if model_ingress(spec['models'][a['model']])}


def _check_v7(spec: dict, v7: bool) -> None:
    """MOMO v7 keys: only with selection.rule tree_adapter_ts; that rule runs frozen adapters, capacity in parents."""
    if spec.get('commit', 'job') not in ('job', 'group'):
        raise SpecError("commit must be 'job' (a job commits when its last group is back) or 'group' (every parent "
                        'group commits as soon as it is graded)')
    if 'max_waiting_slots' in spec and spec.get('commit', 'job') != 'group':
        raise SpecError("max_waiting_slots needs commit 'group' (its draw gate counts parent slots)")
    for k in ('fill_idle', 'fill_idle_waiting_per_model', 'explore_every'):
        if k in spec and spec.get('commit', 'job') != 'group':
            raise SpecError(f"{k} needs commit 'group'")
    if 'fill_idle' in spec and not isinstance(spec['fill_idle'], bool):
        raise SpecError('fill_idle must be true or false')
    if 'fill_idle_no_redirect' in spec:
        nr = spec['fill_idle_no_redirect']
        if not isinstance(nr, list) or not nr or any(m not in spec['models'] for m in nr):
            raise SpecError('fill_idle_no_redirect: expected a non-empty list of model tags of this spec')
        if not spec.get('fill_idle'):
            raise SpecError('fill_idle_no_redirect needs fill_idle true')
    if 'fill_idle_waiting_per_model' in spec:
        w = spec['fill_idle_waiting_per_model']
        if not (_pos_int(w) or isinstance(w, dict) and all(m in spec['models'] and _pos_int(v) for m, v in w.items())):
            raise SpecError('fill_idle_waiting_per_model: expected a positive integer or {model: positive integer}')
        if not spec.get('fill_idle'):
            raise SpecError('fill_idle_waiting_per_model needs fill_idle true')
    ee = spec.get('explore_every', 0)
    if not isinstance(ee, int) or isinstance(ee, bool) or ee < 0:
        raise SpecError('explore_every must be a non-negative integer (0 = off)')
    if spec.get('explore_every'):
        names = {a['name']: a['model'] for a in spec['adapters']}
        bad = [t['tree_id'] for t in spec['trees'] if names.get(f"{t['tree_id']}-a12") != t['owner']]
        if bad:
            raise SpecError(f"explore_every: trees {bad} have no own adapter '<tree_id>-a12' of their owner model")
    if not v7:
        if spec.get('commit', 'job') != 'job':
            raise SpecError("commit 'group' needs selection.rule 'tree_adapter_ts'")
        for k in ('tree_schedule', 'max_parents_per_adapter'):
            if k in spec:
                raise SpecError(f"{k} needs selection.rule 'tree_adapter_ts'")
        for m, mc in spec['models'].items():
            if 'max_parents_per_adapter' in mc:
                raise SpecError(f"models.{m}.max_parents_per_adapter needs selection.rule 'tree_adapter_ts'")
        return
    if spec.get('commit', 'job') == 'group' and 'tree_schedule' in spec:
        raise SpecError("commit 'group' runs the merged pool from job 1: remove tree_schedule")
    v7t = v7_train(spec)
    for k in ('max_waiting_per_model', 'max_block_seconds') + (() if v7t else ('train',)):
        if k in spec:
            raise SpecError(f"{k} does not apply to selection.rule 'tree_adapter_ts' (capacity is slots x "
                            f"parents_per_job parents per model and max_parents_per_adapter; MOMO-train there is "
                            f"train.mode 'v7' only): remove it")
    if trainable_models(spec) and not v7t:
        raise SpecError("selection.rule 'tree_adapter_ts' trains only with train.mode 'v7' (farm_train / train_url "
                        'without it)')
    stray = sorted({t['owner'] for t in spec['trees']} - set(spec['models']))
    if stray:
        raise SpecError(f'tree owners {stray} are not models of the spec (their home_prior is the cells\' p0)')
    ppj = spec['budget'].get('parents_per_job', 8)
    if 'max_parents_per_adapter' in spec and not _pos_int(spec['max_parents_per_adapter']):
        raise SpecError('max_parents_per_adapter must be a positive integer')
    cap_a = spec.get('max_parents_per_adapter', 2 * ppj)
    if cap_a < ppj:
        raise SpecError(f'max_parents_per_adapter must be >= parents_per_job ({ppj}): all parents of a job may draw '
                        'one adapter, and a drawn job is never redrawn')
    caps = adapter_caps(spec)
    for m, mc in spec['models'].items():
        if mc.get('max_parents_per_adapter', ppj) < ppj:
            raise SpecError(f'models.{m}.max_parents_per_adapter must be >= parents_per_job ({ppj})')
    room = sum(min(mc['slots'] * ppj, sum(caps.get(a['name'], cap_a) for a in spec['adapters'] if a['model'] == m))
               for m, mc in spec['models'].items())
    if room < ppj:
        raise SpecError(f'the models can hold {room} parents in flight, fewer than one job ({ppj})')
    if 'tree_schedule' in spec:
        ts = spec['tree_schedule']
        _check_keys(ts, TREE_SCHEDULE_KEYS, set(), 'tree_schedule')
        for k in TREE_SCHEDULE_KEYS:
            lo = 1 if k in ('warmup_steps', 'parents_per_step') else 0
            if k in ts and (not isinstance(ts[k], int) or isinstance(ts[k], bool) or ts[k] < lo):
                raise SpecError(f'tree_schedule.{k} must be an integer >= {lo}')
        from .runner import TREE_SCHEDULE_DEFAULTS
        ts = dict(TREE_SCHEDULE_DEFAULTS, **ts)
        if not 1 <= ts['keep_value'] + ts['keep_gain'] <= len(spec['trees']):
            raise SpecError('tree_schedule: keep_value + keep_gain must be between 1 and the number of trees')


def tree_schedule_jobs(spec: dict) -> tuple[int, int] | None:
    """(phase A jobs, phase B jobs) of a v7 spec with a tree_schedule, when every tree fills its steps."""
    if 'tree_schedule' not in spec:
        return None
    from .runner import TREE_SCHEDULE_DEFAULTS
    ts = dict(TREE_SCHEDULE_DEFAULTS, **spec['tree_schedule'])
    per_step = -(-ts['parents_per_step'] // spec['budget'].get('parents_per_job', 8))
    return (len(spec['trees']) * ts['warmup_steps'] * per_step,
            (ts['keep_value'] + ts['keep_gain']) * ts['phase_b_steps'] * per_step)


def load_pool(spec: dict) -> Pool:
    """The block's merged pool; every adapter's model must be a writer tag of it."""
    pool = Pool.from_trees([TreeSource(t['path'], t['tree_id'], t['owner']) for t in spec['trees']],
                           pending_cap=int(spec.get('pending_cap', 1)), tree_quota=spec.get('tree_quota'),
                           **(dict(roots_eligible=True) if spec['problem'] in ROOTS_ELIGIBLE_PROBLEMS else {}))
    check_writers(pool, spec)
    return pool


def check_writers(pool: Pool, spec: dict) -> None:
    tags = set(pool.writer.values())
    stray = {a['model'] for a in spec['adapters']} - tags
    if stray:
        raise SpecError(f'adapter models {sorted(stray)} match no writer tag in the trees ({sorted(tags)})')


def _trim_log(log_path: Path, keep: int, orphans: str = 'jobs.orphaned.jsonl') -> int:
    """Keep the first `keep` rows of jobs.jsonl (rows are written in completion order, one per job counted in
    jobs_done, before the checkpoint that counts it); move the rest to jobs.orphaned.jsonl. Returns rows moved."""
    if not log_path.exists():
        return 0
    rows = log_path.read_text().splitlines(keepends=True)
    if len(rows) <= keep:
        return 0
    with open(log_path.with_name(orphans), 'a') as f:
        f.writelines(rows[keep:])
    tmp = log_path.with_name(log_path.name + '.tmp')
    tmp.write_text(''.join(rows[:keep]))
    os.replace(tmp, log_path)
    return len(rows) - keep


def _trim_updates(path: Path, rows: list[dict]) -> int:
    """Rewrite updates.jsonl as the checkpoint's update rows (in run order); rows the checkpoint does not hold
    (written after it, then the process died) go to updates.orphaned.jsonl. Returns rows moved."""
    canon = lambda r: json.dumps(r, sort_keys=True, default=str)
    keep = {canon(r) for r in rows}
    old = path.read_text().splitlines() if path.exists() else []
    orphans = [line for line in old if line.strip() and canon(json.loads(line)) not in keep]
    if orphans:
        with open(path.with_name('updates.orphaned.jsonl'), 'a') as f:
            f.writelines(line + '\n' for line in orphans)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(''.join(json.dumps(r, default=str) + '\n' for r in sorted(rows, key=lambda r: (r.get('completed_programs', 0), r['model']))))
    os.replace(tmp, path)
    return len(orphans)


def model_spec_from_env(env: dict, model_tag: str, overrides: dict | None = None, log_path: str = '/tmp/momo'):
    """ModelSpec for a farm model from the client environment of its frozen run (ingress-client-env.json)."""
    from .backends import ModelSpec
    member = env['TTD_ENSEMBLE_MODELS'].split(',')[0].split(':')
    ttd_env = env.get('TTD_ENV', 'erdos_min_overlap')
    if ttd_env not in ENV_CLASSES:
        raise SpecError(f'{model_tag}: TTD_ENV {ttd_env!r} not supported by MOMO')
    mod, cls = ENV_CLASSES[ttd_env]
    fields = dict(model_name=member[0], renderer_name=member[1], env_module=mod, env_class=cls,
                  problem_type=env.get('TTD_PROBLEM_TYPE', ''),
                  phase1_max_tokens=int(env.get('TTD_M0_PHASE1_MAX_TOKENS') or env.get('PHASE1_MAX_TOKENS') or 26000),
                  context_window=int(env.get('TTD_M0_CONTEXT_WINDOW') or env.get('CONTEXT_WINDOW') or 32768),
                  temperature=float(env.get('TEMPERATURE', '1.0')), eval_timeout=int(env.get('EVAL_TIMEOUT', '1100')),
                  grade_wait_timeout=float(env.get('TTD_GRADE_WAIT_TIMEOUT') or 8000.0),
                  num_cpus_per_task=int(env.get('NUM_CPUS_PER_TASK', '1')),
                  eval_backend=env.get('TTD_EVAL_BACKEND') or 'local', log_path=log_path,
                  answer_family=env.get('TTD_ANSWER_MODEL_FAMILY', '') if env.get('TTD_ANSWER_ONLY_CODE') == '1' else '')
    fields.update(overrides or {})
    if mod == 'tpu.science.training_env' and (fields['eval_backend'] != 'local' or fields['num_cpus_per_task'] != 4):
        # ScienceTrainingReward refuses anything else at the first grade: fail before any farm is leased.
        raise SpecError(f"{model_tag}: science envs grade with eval_backend 'local' and 4 CPUs per task, got "
                        f"{fields['eval_backend']!r} / {fields['num_cpus_per_task']}")
    if mod == 'tpu.science.kakeya_env' and fields['eval_backend'] not in ('hybrid', 'farm'):
        # 'local' would grade every 300 s Kakeya program on the MOMO host itself (no farms, load-corrupted areas, no error)
        raise SpecError(f"{model_tag}: Kakeya grades on farms: TTD_EVAL_BACKEND must be 'hybrid' or 'farm', got "
                        f"{fields['eval_backend']!r}")
    return ModelSpec(**fields)


def check_answer_parsing(families: dict[str, str], environ=os.environ) -> None:
    """env.step chooses answer-only parsing from THIS process's TTD_ANSWER_ONLY_CODE (process-wide), and only the
    family is switched per model (backends.answer_family_env). So the farm models must agree on answer-only parsing,
    and the process environment must match them; a model with no family would otherwise parse with whichever family
    another model's step last set."""
    on = {m for m, f in families.items() if f}
    if on and on != set(families):
        raise SpecError(f'answer-only parsing on for {sorted(on)} but off for {sorted(set(families) - on)}')
    want = '1' if on else '0'
    if environ.get('TTD_ANSWER_ONLY_CODE', '0') != want:
        raise SpecError(f"TTD_ANSWER_ONLY_CODE={environ.get('TTD_ANSWER_ONLY_CODE')!r} in this process, but the "
                        f"models' client environments need {want!r}: launch with the frozen runs' client environment")


# Keys of an ingress client env that name THAT ingress run; taken from the grading model's client_env only.
ROUTING_KEYS = frozenset({'RAY_ADDRESS', 'RAY_NAMESPACE', 'RAY_AUTH_TOKEN', 'RAY_AUTH_MODE', 'SKYRL_GRADING_URL',
                          'SKYRL_GRADING_EVENTS', 'SKYRL_GRADING_JOURNAL', 'SKYRL_RUN_ID', 'EXPERIMENT_NAME',
                          'TTD_RUN_DIR', 'TTD_SICK_MARKER'})
# Set by systemd per unit (each ingress unit writes its own value into its client env): never compared or applied.
SYSTEMD_KEYS = frozenset({'INVOCATION_ID', 'JOURNAL_STREAM', 'SYSTEMD_EXEC_PID', 'MANAGERPID', 'NOTIFY_SOCKET',
                          'WATCHDOG_PID', 'WATCHDOG_USEC', 'LISTEN_PID', 'LISTEN_FDS', 'LISTEN_FDNAMES',
                          'MONITOR_EXIT_CODE', 'MONITOR_EXIT_STATUS', 'MONITOR_INVOCATION_ID', 'MONITOR_UNIT',
                          'MONITOR_SERVICE_RESULT', 'CREDENTIALS_DIRECTORY', 'RUNTIME_DIRECTORY', 'STATE_DIRECTORY',
                          'CACHE_DIRECTORY', 'LOGS_DIRECTORY', 'CONFIGURATION_DIRECTORY'})
# Never applied: MOMO talks to each adapter's own ingress (tpu.momo.ingress); trainer urls are unused.
DROPPED_KEYS = frozenset({'SKYRL_BORROWING_URL', 'TTD_FROZEN_BASE_URL', 'TTD_FROZEN_ADAPTER_TAR', 'TINKER_BASE_URL',
                          'TTD_M0_BASE_URL', 'SKYRL_BORROWING_BASE_MODEL', 'PYTHONPATH',
                          'TTD_INIT_STATE_SEED', 'NUM_EPOCHS'}) | SYSTEMD_KEYS
# init seed: MOMO starts from the step-12 trees; NUM_EPOCHS: the trained run's loop length (MOMO's budget rules)
# Per model, handled by MOMO: read into ModelSpec (model_spec_from_env) or switched per env.step (answer_family_env).
PER_MODEL_KEYS = frozenset({'TTD_ENSEMBLE_MODELS', 'TTD_ANSWER_MODEL_FAMILY'}) | frozenset({
    # sampling budgets: read into each model's ModelSpec (model_spec_from_env), never from os.environ by MOMO's
    # rollout path, so models may differ (qubit: Gemma 24576/18432, Qwen 28672/20480 as in their seed runs)
    'CONTEXT_WINDOW', 'PHASE1_MAX_TOKENS'}) | frozenset({
    # trainer settings of a model's own run: MOMO passes them per model (TrainSettings / Config), never via os.environ
    'LEARNING_RATE', 'LORA_RANK', 'KL_PENALTY_COEF', 'LOSS_FN', 'SAVE_EVERY', 'TTD_TRAIN_MAX_SEQ',
    'TTD_ADV_ESTIMATOR', 'TTD_ADV_ESTIMATOR_BETA'})
# MOMO-train: a farm_train model's client env must carry the trained runs' estimator settings (compute_advantages /
# prepare_minibatch read the rho, invalid reward and truncation switch from os.environ) and a sampling progress
# timeout that survives a farm hand-off (the 900 s default kills a sampling batch that waits for a farm).
TRAIN_ENV_KEYS = ('TTD_REJECT_TRUNCATED', 'TTD_ADV_ESTIMATOR')
# estimator-specific settings the trained run must carry (read from os.environ by compute_advantages)
ESTIMATOR_ENV_KEYS = {'piecewise_valid_entropic_centered_adaptive': ('TTD_ADV_PIECEWISE_RHO',),
                      'piecewise_valid_entropic_centered': ('TTD_ADV_PIECEWISE_ALPHA',)}
MIN_SAMPLING_PROGRESS_TIMEOUT = 3600.0


def check_train_env(model: str, env: dict, mc: dict) -> list[str]:
    """SpecError if a farm_train model's client env lacks the trained-run settings; returns warnings."""
    need = TRAIN_ENV_KEYS + ESTIMATOR_ENV_KEYS.get(str(env.get('TTD_ADV_ESTIMATOR', '')), ())
    missing = [k for k in need if not str(env.get(k, '')).strip()]
    if missing:
        raise SpecError(f'models.{model}: client_env {mc.get("client_env")} lacks {missing} (the trained runs\' '
                        f'estimator settings); add them to the profile client_env')
    try:
        timeout = float(env.get('TTD_SAMPLING_PROGRESS_TIMEOUT', 'x'))
    except ValueError:
        timeout = None
    if timeout is None or 0 <= timeout < MIN_SAMPLING_PROGRESS_TIMEOUT:
        raise SpecError(f'models.{model}: TTD_SAMPLING_PROGRESS_TIMEOUT must be >= {MIN_SAMPLING_PROGRESS_TIMEOUT:.0f} '
                        f'(or negative = no stuck detection), got {env.get("TTD_SAMPLING_PROGRESS_TIMEOUT")!r}')
    if 'adv_estimator' in mc and mc['adv_estimator'] != env['TTD_ADV_ESTIMATOR']:
        raise SpecError(f"models.{model}: adv_estimator {mc['adv_estimator']!r} differs from its client env's "
                        f"TTD_ADV_ESTIMATOR {env['TTD_ADV_ESTIMATOR']!r}")
    warnings = []
    lr = env.get('LEARNING_RATE')
    try:
        if lr is not None and not math.isclose(float(lr), float(mc['learning_rate']), rel_tol=1e-9):
            warnings.append(f'models.{model}: learning_rate {mc["learning_rate"]} differs from its client env\'s '
                            f'LEARNING_RATE {lr} (the spec value is used)')
    except ValueError:
        pass
    for key, env_key in (('loss_fn', 'LOSS_FN'), ('kl_penalty_coef', 'KL_PENALTY_COEF')):
        if key in mc and env.get(env_key) is not None and str(mc[key]) != str(env[env_key]):
            warnings.append(f'models.{model}: {key} {mc[key]!r} differs from its client env\'s {env_key} '
                            f'{env[env_key]!r} (the spec value is used)')
    return warnings
PER_MODEL_PREFIXES = ('TTD_M0_',)


def _per_model(key: str) -> bool:
    return key in PER_MODEL_KEYS or key.startswith(PER_MODEL_PREFIXES)


def load_client_envs(spec: dict) -> dict[str, dict]:
    """Each farm model's client environment. v7-train: the estimator / trainer keys of its train_client_env (the
    trained run's) are laid over it (TRAIN_OVERLAY_KEYS)."""
    envs = {}
    for m, mc in spec['models'].items():
        if mc['kind'] not in FARM_KINDS:
            continue
        env = json.loads(Path(mc['client_env']).read_text())
        if mc.get('train_client_env'):
            if not Path(mc['train_client_env']).is_file():
                raise SpecError(f"models.{m}: missing train_client_env {mc['train_client_env']}")
            trained = json.loads(Path(mc['train_client_env']).read_text())
            env.update({k: trained[k] for k in TRAIN_OVERLAY_KEYS if k in trained})
        envs[m] = env
    return envs


def process_environment(spec: dict, envs: dict[str, dict] | None = None) -> tuple[dict, dict, list[str]]:
    """(env to apply to os.environ, info for process-env.json, warnings) from the farm models' client envs.
    Raises SpecError when a process-wide key differs between models (one process cannot honour both)."""
    farm = [m for m, mc in spec['models'].items() if mc['kind'] in FARM_KINDS]
    if not farm:
        return {}, {}, []
    if envs is None:
        envs = load_client_envs(spec)
    grading = spec.get('grading_model') or farm[0]
    shared = {}
    for key in sorted(set().union(*(envs[m] for m in farm))):
        if key in ROUTING_KEYS or key in DROPPED_KEYS or _per_model(key):
            continue
        values = {m: envs[m].get(key) for m in farm}
        if len(set(values.values())) > 1:
            raise SpecError(f'client environments disagree on {key} ({values}); MOMO runs every model in one process '
                            f'and this setting is process-wide')
        shared[key] = values[farm[0]]
    env = dict(shared)
    env.update({k: v for k, v in envs[grading].items() if k in ROUTING_KEYS})
    env['TTD_ANSWER_MODEL_FAMILY'] = envs[grading].get('TTD_ANSWER_MODEL_FAMILY', '')   # switched per step anyway
    warnings = []
    for m in farm:
        if spec['models'][m]['kind'] == 'farm_train':
            warnings += check_train_env(m, envs[m], spec['models'][m])
        ttd_env = envs[m].get('TTD_ENV', 'erdos_min_overlap')
        if spec['problem'] in ('kakeya', 'qubit', 'janestreet') and ttd_env != PROBLEM_ENV[spec['problem']]:   # (older problems: unchanged behaviour)
            # the env class comes from TTD_ENV, not from 'problem': a mismatch would run another problem's env on these trees
            raise SpecError(f"{m}: client env TTD_ENV {ttd_env!r} does not match problem {spec['problem']!r} "
                            f"(expects {PROBLEM_ENV[spec['problem']]!r})")
    if spec['problem'] == 'janestreet':
        # JaneStreetEnv reads its loop at import (class attributes: tree loop, validate_parents, roots eligible) and
        # grades only on the janestreet TPU farms. JANESTREET_* / TTD_JS_* are process-wide keys: the models' client
        # envs must agree on them (checked above) and all reach this process.
        if env.get('TTD_JS_LOOP') != 'tree':
            raise SpecError(f"problem janestreet needs TTD_JS_LOOP=tree in the client environment (the v4 tree loop), "
                            f"got {env.get('TTD_JS_LOOP')!r}")
        if env.get('TTD_EVAL_BACKEND') != 'farm':
            raise SpecError(f"problem janestreet needs TTD_EVAL_BACKEND=farm in the client environment, got "
                            f"{env.get('TTD_EVAL_BACKEND')!r}")
    if spec['problem'] == 'kakeya' and not env.get('SKYRL_GRADER_HASH_FILES'):
        raise SpecError('problem kakeya needs SKYRL_GRADER_HASH_FILES (the slim kakeya list) in the client environment: '
                        'without it the local grader hash covers all of tpu/science and matches no kkfarm')
    if env.get('SKYRL_OPEN_GRADING') != '1':
        warnings.append(f'SKYRL_OPEN_GRADING is not 1: every grade of the block goes only to farms leased by the '
                        f'{grading} ingress at {env.get("SKYRL_GRADING_URL")}, and those are leased only while that '
                        f'adapter has a sampling phase open')
    if spec['problem'] == 'erdos' and not env.get('SKYRL_GRADER_HASH_FILES'):
        warnings.append('problem erdos but SKYRL_GRADER_HASH_FILES is not in the client environment: the local grader '
                        'hash then covers all of tpu/science and will not match slim math-only farms. Set it in the '
                        "profile's client_env (local_notrain drops ambient SKYRL_* settings)")
    info = dict(grading_model=grading, routing_from=spec['models'][grading].get('client_env'),
                grading_url=env.get('SKYRL_GRADING_URL'), applied_keys=sorted(env))
    return env, info, warnings


PREFLIGHT_FAMILY = {'kakeya': 'kakeya', 'erdos': 'math', 'qubit': 'routing', 'janestreet': 'janestreet'}


def grading_preflight(problem: str, environ=os.environ, get=None) -> dict:
    """Before any work: the grader hash this process will send must match the LIVE hash the registry's farms
    advertise on /skyrl/v1/grading/capacity (never what we believe was deployed). 2026-12-11: every kkfarm refused
    the Kakeya runners (client 7c111ef5 vs farms 0e0f9900) and Gemma/Muse graded nothing for 2.4 h.
    Raises SpecError unless at least MOMO_GRADING_PREFLIGHT_MIN (1) ready farms serving the problem's family match;
    a client whose hash cannot be computed also fails here. Returns the counts it found."""
    if environ.get('SKYRL_OPEN_GRADING') != '1' or not environ.get('SKYRL_GRADING_REGISTRY') \
            or environ.get('MOMO_GRADING_PREFLIGHT', '1') == '0':
        return {}
    from tpu.science.grading_transport import local_grader_sha256
    client = local_grader_sha256()
    family = PREFLIGHT_FAMILY.get(problem)
    farms = json.loads(Path(environ['SKYRL_GRADING_REGISTRY']).read_text()).get('farms', [])
    if get is None:
        import httpx

        def get(url):
            r = httpx.get(url, timeout=10, headers={'x-grading-run': 'momo-preflight', 'x-grading-token': 'preflight'})
            r.raise_for_status()
            return r.json()
    seen = {}
    for farm in farms:
        url = (farm.get('internal_url') or farm.get('url') or '').rstrip('/')
        if not url:
            continue
        try:
            capacity = get(url + '/skyrl/v1/grading/capacity')
        except Exception as exc:
            seen[farm.get('name', url)] = f'unreachable ({type(exc).__name__})'
            continue
        if family and family not in (capacity.get('families') or {}):
            continue
        farm_hash = str(capacity.get('grader_sha256'))
        seen[farm.get('name', url)] = 'match' if farm_hash == client and capacity.get('ready', True) else \
            ('not ready' if farm_hash == client else f'grader {farm_hash[:16]}')
    matched = sum(1 for v in seen.values() if v == 'match')
    need = int(environ.get('MOMO_GRADING_PREFLIGHT_MIN', '1'))
    summary = {}
    for v in seen.values():
        summary[v] = summary.get(v, 0) + 1
    if matched < need:
        raise SpecError(f'grading preflight: {matched} of {len(seen)} {family or "any"} farms in '
                        f'{environ["SKYRL_GRADING_REGISTRY"]} accept client grader {client[:16]} (need {need}): '
                        f'{summary}. Fix SKYRL_GRADER_HASH_FILES in the client env (the farms\' shipped modules).')
    return dict(client_grader=client[:16], family=family, matched=matched, farms=len(seen), summary=summary)


def attach_parent_validation(runner, spec: dict, expanders: dict) -> None:
    """After the env classes are built: the pool's roots_eligible must be what the env classes say
    (puct_roots_eligible), and an env with the validate_parents hook (Jane Street v4) gives the runner its parent
    validation (backends.parent_validator). Every other problem: nothing is set."""
    env_types = []
    for e in expanders.values():
        for u in (getattr(e, 'units', None) or {'': e}).values():
            if getattr(u, '_env_type', None) is not None:
                env_types.append(u._env_type)
    want = runner.pool.roots_eligible
    got = {bool(getattr(t, 'puct_roots_eligible', False)) for t in env_types}
    if got - {want} or (want and not env_types):
        raise SpecError(f"problem {spec['problem']!r}: the pool has roots_eligible={want} but the env classes say "
                        f"{sorted(got)} (janestreet: every model must be a farm model whose env was imported with "
                        f"TTD_JS_LOOP=tree; a resumed out_dir must come from the same problem)")
    from .backends import parent_validator
    validators = [v for v in map(parent_validator, env_types) if v is not None]
    if want and (len(validators) != len(env_types)
                 or any(mc['kind'] not in FARM_KINDS for mc in spec['models'].values())):
        raise SpecError(f"problem {spec['problem']!r} needs farm models only, each with the env's validate_parents hook")
    if validators:
        runner.validate_parents = validators[0]     # (one process, one env module: every model's hook is the same)


def apply_process_environment(env: dict, environ=os.environ) -> list[str]:
    """Set `env` in this process; returns the keys whose ambient value it replaced."""
    replaced = sorted(k for k, v in env.items() if k in environ and environ[k] != v)
    environ.update(env)
    return replaced


def _status(url: str, timeout: float = 10.0, adapter: str | None = None) -> dict:
    """GET <url>/status. adapter (v7-train Inkling): ?adapter=<name>, which a multi-adapter shim answers with that
    adapter's state (a single-adapter shim ignores the query)."""
    import httpx
    r = httpx.get(url.rstrip('/') + '/status', timeout=timeout, params={'adapter': adapter} if adapter else None)
    r.raise_for_status()
    return r.json()


def check_ingress_alive(name: str, info: dict, status=None) -> None:
    """A ready file outlives a SIGKILLed ingress runner: its pid must run and its url must answer /status with the
    instance the file names."""
    pid = info.get('pid')
    if pid:
        try:
            os.kill(int(pid), 0)
        except ProcessLookupError:
            raise SpecError(f'adapter {name}: ingress runner pid {pid} is gone (stale ready file)') from None
        except PermissionError:
            pass
    try:
        st = (status or _status)(info["url"])
    except Exception as exc:
        raise SpecError(f"adapter {name}: ingress {info['url']} not answering ({type(exc).__name__}: {exc})") from None
    if info.get('instance') and st.get('instance') != info['instance']:
        raise SpecError(f"adapter {name}: ingress {info['url']} is instance {st.get('instance')}, the ready file names "
                        f"{info['instance']} (restarted; wait for its new ready file)")


def _ingress_url(a: dict, status=None) -> str:
    if 'ingress_url' in a:
        check_ingress_alive(a['name'], {'url': a['ingress_url']}, status)
        return a['ingress_url']
    info = json.loads(Path(a['ingress_ready']).read_text())
    check_ingress_alive(a['name'], info, status)
    if info.get('sha256'):
        import hashlib
        h = hashlib.sha256()
        with open(a['tar'], 'rb') as f:
            for block in iter(lambda: f.read(1 << 20), b''):
                h.update(block)
        if h.hexdigest() != info['sha256']:
            raise SpecError(f"adapter {a['name']}: tar {a['tar']} is not the adapter committed on {info['url']}")
    return info['url']


def _model_ingress_url(m: str, mc: dict, tars: dict[str, str], status=None) -> str:
    """The model-level ingress of farm model `m`: alive (as an adapter ingress), and when its ready file lists the
    adapters it committed (local_notrain --adapter-tars), every spec tar of the model must be one of them."""
    if 'ingress_url' in mc:
        check_ingress_alive(m, {'url': mc['ingress_url']}, status)
        return mc['ingress_url']
    info = json.loads(Path(mc['ingress_ready']).read_text())
    check_ingress_alive(m, info, status)
    if info.get('adapters'):
        import hashlib
        committed = {a.get('sha256') for a in info['adapters']}
        for name, tar in tars.items():
            h = hashlib.sha256()
            with open(tar, 'rb') as f:
                for block in iter(lambda: f.read(1 << 20), b''):
                    h.update(block)
            if h.hexdigest() not in committed:
                raise SpecError(f"adapter {name}: tar {tar} is not one of the adapters committed on the {m} model "
                                f"ingress {info['url']}")
    return info['url']


class FakeExpander(Expander):
    """--dry-run: deterministic children around the parent's value; ~20 % beat their parent, ~30 % invalid.
    trainable: train() only counts (MOMO-train per-model update / checkpoint path end to end on CPU)."""
    def __init__(self, seed: int, delay: float = 0.0, trainable: bool = False):
        self.rng, self.delay, self.trainable = random.Random(seed), delay, trainable
        self.version = 0
        self.versions: dict[str, int] = {}

    def job_version(self, ext):
        return self.versions.pop(ext, None)

    async def train(self, job_ids, hooks):
        cancelled = await hooks.before_publish()
        self.version += 1
        await hooks.after_publish()
        return dict(n_groups=8 * len(job_ids), dry_run=True, version=self.version, cancelled=cancelled)

    def train_state(self):
        return dict(version=self.version)

    def restore_train_state(self, state):
        self.version = int(state.get('version', 0))

    async def expand(self, adapter, parents, children):
        from .runner import JOB_ID
        if self.trainable and JOB_ID.get():
            self.versions[JOB_ID.get()] = self.version
        if self.delay:
            await asyncio.sleep(self.delay)
        out = []
        for p in parents:
            pv = float(p.get('value') or 0.0)
            kids = []
            for i in range(children):
                r = self.rng.random()
                if r < 0.3:
                    kids.append(ChildResult(code='', value=None))
                else:
                    v = pv + (abs(pv) * 1e-3 + 1e-6) * (self.rng.random() - 0.8)
                    kids.append(ChildResult(code=f'# dry {adapter.name} {p["id"][:8]} {i} {r:.6f}', value=v))
            out.append(ParentResult(p['id'], kids))
        return out


def build(spec: dict, *, dry_run: bool = False, resume: bool = False):
    out = Path(spec['out_dir'])
    out.mkdir(parents=True, exist_ok=True)
    lock = lock_out_dir(out)
    b = spec['budget']
    ppj, ch = b.get('parents_per_job', 8), b.get('children', 32)
    tr = spec.get('train') or {}
    trainable = set(trainable_models(spec))
    v7 = spec['selection'].get('rule') == 'tree_adapter_ts'
    v7t = v7_train(spec)
    cfg = RunConfig(budget_programs=b['jobs'] * ppj * ch, parents_per_job=ppj, children=ch, eps=float(spec.get('eps', 0.0)),
                    # (commit 'group': only a safety bound on open job records; the draw gate counts parent slots)
                    max_outstanding=int(spec.get('max_outstanding', 4 * sum(mc['slots'] for mc in spec['models'].values())
                                                 if spec.get('commit') == 'group' else 40 if v7 else 16)),
                    max_waiting_slots=int(spec.get('max_waiting_slots', 8)),
                    fill_idle=bool(spec.get('fill_idle', False)),
                    fill_idle_no_redirect=frozenset(spec.get('fill_idle_no_redirect', ())),
                    fill_idle_waiting=(dict(spec['fill_idle_waiting_per_model'])
                                       if isinstance(spec.get('fill_idle_waiting_per_model'), dict) else
                                       {m: int(spec['fill_idle_waiting_per_model']) for m in spec['models']}
                                       if 'fill_idle_waiting_per_model' in spec else {}),
                    explore_every=int(spec.get('explore_every', 0)),
                    tree_schedule=dict(spec['tree_schedule']) if 'tree_schedule' in spec else None,
                    max_parents_per_adapter=int(spec.get('max_parents_per_adapter', 0)),
                    adapter_caps=adapter_caps(spec) if v7 else {},
                    commit=str(spec.get('commit', 'job')),
                    groups_path=str(out / 'groups.jsonl') if spec.get('commit') == 'group' else None,
                    max_waiting_per_model=int(spec.get('max_waiting_per_model', 1)), max_failures=int(spec.get('max_failures', 50)),
                    checkpoint_every=int(spec.get('checkpoint_every', 4)), checkpoint_path=str(out / 'checkpoint.json'),
                    log_path=str(out / 'jobs.jsonl'), job_timeout=float(spec.get('job_timeout_seconds', 3 * 3600)) or None,
                    backoff_base=float(spec.get('failure_backoff_seconds', 30)),
                    max_identical_failures=int(spec.get('max_identical_failures', 8)),
                    train_every_jobs=int(tr.get('every_jobs', 0)),
                    train_mode=str(tr.get('mode', 'v3')),
                    groups_per_update=int(tr.get('update_groups' if v7t else 'groups_per_update', 16)),
                    inflight_fb=int(tr.get('inflight_fb', 2)),
                    dispatch_fallback_seconds=float(tr.get('dispatch_fallback_seconds', 0)),
                    drain_timeout=float(tr.get('drain_timeout_seconds', 0)),
                    train_frozen=bool(tr.get('frozen', False)),
                    update_timeout=float(tr.get('update_timeout_seconds', 7200)),
                    pause_on_update=bool(tr.get('pause_on_update', False)),
                    pause_deadline=float(tr['pause_deadline_seconds']) if tr.get('pause_deadline_seconds') else None,
                    max_block_seconds=float(spec.get('max_block_seconds', 600)),
                    health_zero_valid_jobs=int((spec.get('health') or {}).get('zero_valid_jobs', 0)),
                    health_window=int((spec.get('health') or {}).get('window_jobs', 4)),
                    health_min_valid=dict((spec.get('health') or {}).get('min_valid_rate') or {}),
                    job_prefix=spec.get('block') or '', updates_path=str(out / 'updates.jsonl'))
    adapters = []
    for a in spec['adapters']:
        kind = spec['models'][a['model']]['kind']
        if kind == 'farm' or (kind == 'farm_train' and v7t):
            adapters.append(Adapter(a['name'], a['model'], a['tar'], {}))
        elif kind == 'farm_train':
            adapters.append(Adapter(a['name'], a['model'], spec['models'][a['model']]['state_path'], {}))
        else:
            adapters.append(Adapter(a['name'], a['model'], a['sampler_path'], {'key_name': a['key_name']}))
    sel = spec['selection']
    if v7:
        selector = TreeAdapterSelector(adapters, sel['home_prior'], {t['tree_id']: t['owner'] for t in spec['trees']},
                                       rho=float(sel.get('rho', 0.5)), k=float(sel.get('k', 4.0)),
                                       k_own=float(sel['k_own']) if 'k_own' in sel else None,
                                       k_off=float(sel['k_off']) if 'k_off' in sel else None,
                                       off_prior=str(sel.get('off_prior', 'owner')),
                                       gamma=float(sel.get('gamma', 0.9)), pool_share=float(sel.get('pool_share', 1.0)),
                                       seed=spec.get('seed'))
    else:
        selector = TableSelector(adapters, sel['home_prior'], rho=float(sel.get('rho', 0.5)),
                                 k_own=float(sel.get('k_own', 20.0)), k_off=float(sel.get('k_off', 8.0)),
                                 seed=spec.get('seed'), uniform=sel.get('rule', 'table') == 'uniform')
    slots = {m: mc['slots'] for m, mc in spec['models'].items()}
    if dry_run and v7t:
        from .runner import AdapterSetExpander
        expanders = {}
        for i, m in enumerate(sorted(spec['models'])):
            seed = (spec.get('seed') or 0) + i
            expanders[m] = AdapterSetExpander({a['name']: FakeExpander(seed + 100 * j, trainable=True)
                                               for j, a in enumerate(spec['adapters']) if a['model'] == m}) \
                if m in trainable else FakeExpander(seed)
    elif dry_run:
        expanders = {m: FakeExpander((spec.get('seed') or 0) + i, trainable=m in trainable)
                     for i, m in enumerate(sorted(spec['models']))}
    else:
        from .backends import (AdapterTrainExpander, FarmExpander, HttpTinkerExpander, ModelIngressExpander,
                               ModelIngressPublisher, TrainableFarmExpander, TrainSettings)
        from .runner import AdapterSetExpander
        envs = load_client_envs(spec)
        penv, info, warnings = process_environment(spec, envs)
        for w in warnings:
            logger.warning('%s', w)
        replaced = apply_process_environment(penv)
        if replaced:
            logger.warning('client environment replaced ambient %s', replaced)
        if info:
            atomic_write_json(str(out / 'process-env.json'), dict(info, replaced_ambient=replaced, warnings=warnings))
            logger.info('process environment from %s (grading via %s): %d keys', info['routing_from'],
                        info['grading_url'], len(info['applied_keys']))
        preflight = grading_preflight(spec['problem'])
        if preflight:
            logger.info('grading preflight: %s', preflight)
        expanders, families = {}, {}
        for m, mc in spec['models'].items():
            if mc['kind'] in FARM_KINDS:
                env = envs[m]
                ms = model_spec_from_env(env, m, mc.get('overrides'), log_path=str(out / 'rollouts' / m))
                families[m] = ms.answer_family
                if mc['kind'] == 'farm_train' and v7t:
                    # every adapter of the model: its own unit, all on the model's ONE trainer (trainer steps
                    # serialized by the shared lock), each served by its own frozen ingress
                    fields = {k: mc[k] for k in TRAIN_SETTING_KEYS if k in mc}
                    fields.setdefault('adv_estimator', env['TTD_ADV_ESTIMATOR'])
                    fields.pop('ingress_url', None)          # (model-level ingress url: not a trainer setting)
                    lock, units = asyncio.Lock(), {}
                    publisher = model_url = None
                    if model_ingress(mc):
                        # multi-LoRA serving: the model's ONE ingress holds all its adapters; a publish replaces
                        # only that adapter's slot there (backends.ModelIngressPublisher)
                        tars = {a['name']: a['tar'] for a in spec['adapters'] if a['model'] == m}
                        model_url = _model_ingress_url(m, mc, tars)
                        publisher = ModelIngressPublisher(model_url, tars, model_name=ms.model_name,
                                                          phase_namespace=str(out.resolve()))
                    for a in spec['adapters']:
                        if a['model'] != m:
                            continue
                        settings = TrainSettings(**fields, state_path=a.get('state_path', ''),
                                                 log_path=str(out / 'train' / m / a['name']))
                        units[a['name']] = AdapterTrainExpander(
                            ms, settings, a['name'], ingress_url=model_url or _ingress_url(a), tar_path=a['tar'],
                            trainer_lock=lock, source=a.get('import'), base_model=mc.get('import_base_model'),
                            publisher=publisher, phase_namespace=str(out.resolve()))
                    expanders[m] = AdapterSetExpander(units)
                elif mc['kind'] == 'farm_train':
                    fields = {k: mc[k] for k in TRAIN_SETTING_KEYS if k in mc}
                    fields.setdefault('adv_estimator', env['TTD_ADV_ESTIMATOR'])   # checked by process_environment
                    settings = TrainSettings(**fields, log_path=str(out / 'train' / m))
                    check_ingress_alive(m, {'url': settings.ingress_url or settings.trainer_url})
                    name = next(a['name'] for a in spec['adapters'] if a['model'] == m)
                    expanders[m] = TrainableFarmExpander(ms, settings, name, phase_namespace=str(out.resolve()))
                elif model_ingress(mc):
                    tars = {a['name']: a['tar'] for a in spec['adapters'] if a['model'] == m}
                    expanders[m] = ModelIngressExpander(ms, _model_ingress_url(m, mc, tars), tars,
                                                        phase_namespace=str(out.resolve()))
                else:
                    ingress_for = {a['name']: _ingress_url(a) for a in spec['adapters'] if a['model'] == m}
                    # Phase ids derive from the block's out_dir, so a resumed run recognises its own stale phases.
                    expanders[m] = FarmExpander(ms, ingress_for, phase_namespace=str(out.resolve()))
                # Build the env class now: for science envs this runs ray.init (training_env.connect), whose driver
                # SIGTERM handler must be in place BEFORE run_until_signal installs MOMO's, not mid-run.
                expanders[m].prepare()
            elif v7t and m in trainable:
                units = {}
                for a in spec['adapters']:
                    if a['model'] == m:
                        sample, train = tinker_urls(spec, a)
                        units[a['name']] = HttpTinkerExpander(sample, train_url=train, train_adapter=a['name'],
                                                              train_ref=a['sampler_path'], send_adapter=True)
                expanders[m] = AdapterSetExpander(units)
            else:
                ad = next(a for a in spec['adapters'] if a['model'] == m) if mc.get('train_url') else {}
                expanders[m] = HttpTinkerExpander(mc['shim_url'], train_url=mc.get('train_url'),
                                                  train_adapter=ad.get('name'), train_ref=ad.get('sampler_path'))
        check_answer_parsing(families)
    if resume and Path(cfg.checkpoint_path).exists():
        try:
            runner = MomoRunner.resume(cfg.checkpoint_path, selector, expanders, slots, cfg)
        except ValueError as exc:      # selector records from another rule / settings (select.TableSelector.load)
            raise SpecError(f'--resume: {exc}') from exc
        runner.pool.pending_cap = int(spec.get('pending_cap', 1))
        runner.pool.tree_quota = {str(t): int(q) for t, q in (spec.get('tree_quota') or {}).items()}
        check_writers(runner.pool, spec)
        if not dry_run:
            for m, mc in spec['models'].items():
                if mc['kind'] == 'tinker' and m in trainable and v7t:
                    for a in spec['adapters']:
                        if a['model'] == m:
                            st = expanders[m].units[a['name']].train_state()
                            check_train_shim_resume(a['name'], tinker_urls(spec, a)[1], int(st.get('version', 0)),
                                                    st.get('sampler_path') or a['sampler_path'],
                                                    status=lambda u, n=a['name']: _status(u, adapter=n))
                elif mc['kind'] == 'tinker' and mc.get('train_url'):
                    ad = next(a for a in spec['adapters'] if a['model'] == m)
                    st = expanders[m].train_state()
                    check_train_shim_resume(m, mc['train_url'], int(st.get('version', 0)),
                                            st.get('sampler_path') or ad['sampler_path'])
        moved = _trim_log(Path(cfg.log_path), runner.jobs_done)
        if moved:
            logger.warning('--resume: %d jobs.jsonl rows after the checkpoint moved to jobs.orphaned.jsonl', moved)
        if cfg.groups_path:
            moved = _trim_log(Path(cfg.groups_path), runner.groups_done, orphans='groups.orphaned.jsonl')
            if moved:
                logger.warning('--resume: %d groups.jsonl rows after the checkpoint moved to groups.orphaned.jsonl',
                               moved)
        if runner.train_on:
            moved = _trim_updates(Path(cfg.updates_path), [u for st in runner.train.values() for u in st['updates']])
            if moved:
                logger.warning('--resume: %d updates.jsonl rows not in the checkpoint moved to updates.orphaned.jsonl',
                               moved)
    else:
        if resume:
            logger.warning('--resume: no checkpoint at %s, starting fresh', cfg.checkpoint_path)
            _trim_log(Path(cfg.log_path), 0)
            if cfg.groups_path:
                _trim_log(Path(cfg.groups_path), 0, orphans='groups.orphaned.jsonl')
        elif Path(cfg.log_path).exists() or Path(cfg.checkpoint_path).exists():
            raise SpecError(f'{out} holds a previous run: use --resume or a fresh out_dir')
        if not dry_run:
            for m, mc in spec['models'].items():
                if mc['kind'] == 'tinker' and m in trainable and v7t:
                    for a in spec['adapters']:
                        if a['model'] == m:
                            check_train_shim_fresh(a['name'], tinker_urls(spec, a)[1], a['sampler_path'],
                                                   status=lambda u, n=a['name']: _status(u, adapter=n))
                elif mc['kind'] == 'tinker' and mc.get('train_url'):
                    ad = next(a for a in spec['adapters'] if a['model'] == m)
                    check_train_shim_fresh(m, mc['train_url'], ad['sampler_path'])
        runner = MomoRunner(load_pool(spec), selector, expanders, slots, cfg)
    if not dry_run:
        attach_parent_validation(runner, spec, expanders)
    runner.out_dir_lock = lock     # held for the life of the process
    return runner, cfg


def check_train_shim_fresh(model: str, train_url: str, sampler_path: str, status=None) -> None:
    """A FRESH MOMO-train run needs a fresh Inkling training shim: update 0, no stored jobs, newest version = the
    spec's step-12 sampler. A store left by an earlier run (e.g. the smoke) would make its recorded updates look
    already applied (Fable review 2026-11-27); a different start checkpoint would only surface as a 409 at the first
    update, hours in."""
    st = (status or _status)(train_url)
    problems = []
    if int(st.get('update', -1)) != 0:
        problems.append(f"update {st.get('update')} (expected 0)")
    if int(st.get('jobs_stored', 0) or 0) != 0:
        problems.append(f"{st.get('jobs_stored')} jobs already stored")
    if st.get('newest_sampler') != sampler_path:
        problems.append(f"newest_sampler {st.get('newest_sampler')!r} != spec sampler_path {sampler_path!r}")
    if problems:
        raise SpecError(f'models.{model}: training shim at {train_url} is not fresh for this run: '
                        + '; '.join(problems) + ' (start the shim with a new store/tag from the step-12 state)')


def check_train_shim_resume(model: str, train_url: str, version: int, sampler_path: str, status=None) -> None:
    """--resume: the shim must be this run's store. Its update is MOMO's version, or version + 1 when the reply of
    an update was lost before MOMO's checkpoint (the persisted intent replays it, idempotently); at version the
    newest sampler must be the one MOMO samples from. Otherwise (a restarted shim with another tag / from another
    state) the run would sample for hours and then 409 at the first update (Fable review 2026-11-27)."""
    st = (status or _status)(train_url)
    update = int(st.get('update', -1))
    if update not in (version, version + 1):
        raise SpecError(f'models.{model}: training shim at {train_url} is at update {update}, MOMO at {version}: '
                        f"not this run's store (tag {st.get('tag')!r})")
    if update == version and st.get('newest_sampler') != sampler_path:
        raise SpecError(f"models.{model}: training shim at {train_url} newest_sampler {st.get('newest_sampler')!r} "
                        f"!= MOMO's {sampler_path!r} at update {version}")


def lock_out_dir(out: Path):
    """Exclusive flock on out_dir/.momo.lock: a second MOMO on the same block (same host) refuses to start instead
    of interleaving checkpoints and jobs.jsonl. GPFS flocks are node-local: run a block's MOMO on one host only."""
    import fcntl
    key = str((out / '.momo.lock').resolve())
    if key in _OUT_DIR_LOCKS:          # this process already holds it (a build after a cancelled run)
        return _OUT_DIR_LOCKS[key]
    fh = open(out / '.momo.lock', 'a+')
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        raise SpecError(f'{out} is in use by another MOMO process (lock {out / ".momo.lock"})') from None
    fh.seek(0)
    fh.truncate()
    fh.write(f'{os.getpid()}\n')
    fh.flush()
    _OUT_DIR_LOCKS[key] = fh
    return fh


_OUT_DIR_LOCKS: dict = {}


async def run_until_signal(runner: MomoRunner) -> dict:
    """runner.run(), cancelled on SIGTERM / SIGINT: in-flight jobs are cancelled (refunded) and run() writes its
    final checkpoint before the CancelledError reaches main()."""
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    sigs = (signal.SIGTERM, signal.SIGINT)
    stopping = []

    def on_signal():
        # One-shot: a second signal must not cancel run()'s cleanup (phase ends with cancel, final checkpoint).
        if stopping:
            logger.warning('already stopping: waiting for the final checkpoint and phase ends')
            return
        stopping.append(True)
        task.cancel()

    def install():
        for sig in sigs:
            loop.add_signal_handler(sig, on_signal)
        return {sig: signal.getsignal(sig) for sig in sigs}

    installed = install()

    async def guard():
        # ray.init installs the driver's own SIGTERM handler (sys.exit: no final checkpoint, phases left open).
        # build() starts Ray before this point; should anything still replace ours later, put it back.
        nonlocal installed
        while True:
            await asyncio.sleep(1.0)
            if any(signal.getsignal(sig) is not installed[sig] for sig in sigs):
                logger.warning('signal handler replaced (ray.init?): reinstalling the MOMO SIGTERM/SIGINT handler')
                installed = install()

    guard_task = asyncio.create_task(guard(), name='momo-signal-guard')
    try:
        return await runner.run()
    finally:
        guard_task.cancel()
        await asyncio.gather(guard_task, return_exceptions=True)
        for sig in sigs:
            loop.remove_signal_handler(sig)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('spec')
    p.add_argument('--resume', action='store_true', help='continue from out_dir/checkpoint.json')
    p.add_argument('--dry-run', action='store_true', help='fake expanders, no network (CPU end-to-end check)')
    p.add_argument('--validate-only', action='store_true', help='check the spec and the merged trees, then exit')
    p.add_argument('--static', action='store_true',
                   help='with --validate-only: skip client_env / ingress_ready (written by the running ingresses)')
    p.add_argument('--frozen-control', action='store_true',
                   help='MOMO-train control: the spec\'s update schedule with every update skipped (sets train.frozen)')
    args = p.parse_args(argv)
    if args.static and not args.validate_only:
        p.error('--static only applies to --validate-only')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    spec = load_spec(args.spec, runtime_files=not args.static)
    if args.frozen_control:
        if 'train' not in spec:
            p.error('--frozen-control needs a spec with a train block')
        if spec['train'].get('mode') in ('v6', 'v7'):
            p.error('--frozen-control is not available in train.mode v6 / v7 (the control is a run without a train '
                    'block)')
        spec['train']['frozen'] = True
    if args.validate_only:
        pool = load_pool(spec)
        if not args.static:
            for w in process_environment(spec)[2]:
                print(f'warning: {w}')
        b = spec['budget']
        programs = b['jobs'] * b.get('parents_per_job', 8) * b.get('children', 32)
        print(f"spec ok{' (static: ingress files not checked)' if args.static else ''}: {len(spec['trees'])} trees "
              f"({len(pool.states)} states, writers {sorted(set(pool.writer.values()))}), {len(spec['adapters'])} "
              f"adapters, models {sorted(spec['models'])}, budget {programs} programs"
              + ((f", train v7: every adapter of {trainable_models(spec)} updates after "
                  f"{spec['train'].get('update_groups', 16)} of its own groups" if spec['train'].get('mode') == 'v7' else
                  f", train v6 every {spec['train'].get('groups_per_update', 16)} groups (trainable "
                  f"{trainable_models(spec)})" if spec['train'].get('mode') == 'v6' else
                  f", train every {spec['train']['every_jobs']} jobs (trainable {trainable_models(spec)}"
                  f"{', FROZEN control' if spec['train'].get('frozen') else ''})") if 'train' in spec else '')
              + (', v7 per-parent Thompson over (tree, adapter)'
                 + (f", tree schedule: phase A {tree_schedule_jobs(spec)[0]} jobs, B {tree_schedule_jobs(spec)[1]}, "
                    f"C {b['jobs'] - sum(tree_schedule_jobs(spec))}" if 'tree_schedule' in spec else '')
                 + (', commit per group' if spec.get('commit') == 'group' else '')
                 if spec['selection'].get('rule') == 'tree_adapter_ts' else ''))
        return 0
    runner, cfg = build(spec, dry_run=args.dry_run, resume=args.resume)
    t0 = time.time()
    try:
        summary = asyncio.run(run_until_signal(runner))
    except asyncio.CancelledError:
        logger.warning('stopped by signal after %d jobs; checkpoint written to %s (continue with --resume)',
                       runner.jobs_done, cfg.checkpoint_path)
        return 143
    out = Path(spec['out_dir'])
    atomic_write_json(str(out / 'pool_final.json'), runner.pool.to_dict())
    summary.update(block=spec.get('block'), problem=spec['problem'], dry_run=args.dry_run,
                   budget_programs=cfg.budget_programs, seconds=round(time.time() - t0, 1))
    atomic_write_json(str(out / 'summary.json'), summary)
    print(json.dumps({k: v for k, v in summary.items() if k != 'records'}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
