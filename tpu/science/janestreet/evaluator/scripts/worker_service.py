"""A persistent per-chip grading worker.

One of these owns one TPU chip for the life of a search. It pays the day load
(~5 s) and the tool precompile (~58 s) once, then grades candidates back to back,
which is the difference between ~2 chip-min per candidate and ~3 chip-min.

Protocol: newline-delimited JSON over a Unix socket, one request per connection or
many on the same connection, served strictly one at a time because the chip is one.

  request   {"request_id": "...", "source": "<candidate python>", "label": "..."}
  response  {"request_id": ..., "status": "ok"|..., "reward": 0.63, "weighted_r2": ...,
             "feedback": "=== Evaluator feedback ===...", "record": {...}}

A `{"op": "ping"}` request answers {"status": "ready", ...} without touching the
chip, and `{"op": "shutdown"}` stops the service.
"""
from __future__ import annotations
import argparse, json, os, socket, sys, threading, time, traceback
from pathlib import Path

import numpy as np
import jax

jax.config.update("jax_default_matmul_precision", "highest")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jsonline import feedback as fb
from jsonline.evaluator import DayStore
from jsonline.run import run_window, reward_from
sys.path.insert(0, str(Path(__file__).resolve().parent))
from grade import build_workers

SOURCE_CHARACTER_CAP = 4000


def metrics_line(request, response, state):
    """One compact row per grade, so the pass mix is visible from step 1.

    The full record is also written when --record-dir is given, but a run's cost is
    driven by passes per network-morning and that has to be watchable without
    parsing a JSON document per candidate.
    """
    r = response.get('record') or {}
    passes = r.get('passes') or {}
    rpc = r.get('rpc_s', 0.) or 0.
    return {
        'at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'request_id': response.get('request_id'),
        'label': r.get('label') or request.get('label', ''),
        'status': response.get('status'),
        'reward': response.get('reward'),
        'weighted_r2': response.get('weighted_r2'),
        'u': r.get('u'),
        'days': r.get('days'),
        'grade_wall_s': round(r.get('grade_wall_s', 0.) or 0., 2),
        'tool_s': round(rpc, 2),
        'candidate_python_s': round(
            max((r.get('candidate_python_and_rpc_s', 0.) or 0.) - rpc, 0.), 2),
        'tool_calls': r.get('rpc_calls'),
        # The cost driver: passes per network per morning, per architecture.
        'passes_mean': {a: round(v.get('mean', 0.), 3) for a, v in passes.items()},
        'passes_max': {a: round(v.get('max', 0.), 3) for a, v in passes.items()},
        'passes_mean_overall': round(
            max((v.get('mean', 0.) for v in passes.values()), default=0.), 3),
        'peak_hbm_gib': (round(r['peak_hbm_gib'], 2)
                         if r.get('peak_hbm_gib') is not None else None),
        'determinism_max_param_diff': r.get('determinism_max_param_diff'),
        'window': [state['first'], state['last']],
        'chip': state['chip'],
        'graded': response.get('graded'),
        'diagnostic_s': round(((r.get('diagnostics') or {}).get('seconds') or 0.), 2),
    }


# How far past the window's own wall limit a grade may run before this worker gives up
# on it. run_window bounds what it can see -- the candidate's messages and its own tool
# calls -- but not a single on-device call that never returns. Past this the worker can
# no longer be trusted to be idle, so it answers 'timeout' and exits; the supervisor
# restarts it (~75 s) and the chip comes back. Without it the thread stays wedged, the
# client waits out its own longer timeout, and the grade is charged to the farm as an
# infrastructure fault instead of to the rule.
HARD_DEADLINE_MARGIN_S = 120


# The grader's own extra forwards on a diagnostics grade are not the rule's time; the hard
# deadline moves out by this much so a slow-but-legal rule is not killed for them.
DIAGNOSTICS_ALLOWANCE_S = 180


def _timeout_response(limit_s, state):
    record = {'status': 'timeout', 'days': 0,
              'failure': {'status': 'timeout',
                          'message': f'the rule did not finish within {limit_s:.0f} s',
                          'where': 'window',
                          'hint': 'do less work per morning: fewer tool calls, '
                                  'fewer replayed days, smaller intermediates'}}
    return {'status': 'timeout', 'reward': 0.,
            'feedback': fb.render(record, state['calibration']), 'record': record}


def serve_one(request, state):
    source = request.get('source') or ''
    if len(source) > state['source_cap']:
        record = {'status': 'invalid_output', 'days': 0,
                  'failure': {'status': 'invalid_output',
                              'message': f'source is {len(source)} characters; '
                                         f'cap is {state["source_cap"]:,}',
                              'where': 'answer', 'hint': 'shorten the rule'}}
        return {'status': 'invalid_output', 'reward': 0.,
                'feedback': fb.render(record, state['calibration']), 'record': record}
    t0 = time.time()
    box = {}
    # Per request, so one worker serves both kinds of grade: validation grades ask for the
    # before/after-update forecasts, hidden-test grades do not pay for them.
    diagnostics = bool(request.get('diagnostics', state.get('diagnostics')))

    def work():
        try:
            box['record'] = run_window(state['store'], state['workers'], source=source,
                                       secret=state['secret'], pass_cap=state['pass_cap'],
                                       wall_limit_s=state['wall_limit_s'],
                                       diagnostics=diagnostics)
        except BaseException as exc:                      # re-raised on the main thread
            box['error'] = exc

    hard = ((state['wall_limit_s'] or 0) + HARD_DEADLINE_MARGIN_S
            + (DIAGNOSTICS_ALLOWANCE_S if diagnostics else 0))
    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    thread.join(hard if state['wall_limit_s'] else None)
    if thread.is_alive():
        state['abandoned'] = True                         # main() exits after replying
        return _timeout_response(hard, state)
    if 'error' in box:
        raise box['error']
    record = box['record']
    record['grade_wall_s'] = time.time() - t0
    record['label'] = request.get('label', '')
    reward = 0.
    if record['status'] == 'ok' and state['calibration']:
        reward, u = reward_from(record['weighted_r2'],
                                state['calibration']['r2_noadapt'],
                                state['calibration']['r2_base'])
        record['reward'] = reward; record['u'] = u
        record['delta_r2_vs_base'] = record['weighted_r2'] - state['calibration']['r2_base']
        record['paired_se'] = fb.paired_se_vs_baseline(record, state['calibration'])
    return {'status': record['status'], 'reward': reward,
            'weighted_r2': record.get('weighted_r2'),
            'feedback': fb.render(record, state['calibration'],
                                  pass_cap=state['pass_cap']),
            'record': record}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--normalization', type=Path, required=True)
    p.add_argument('--ckpt', type=Path, required=True)
    p.add_argument('--pattern', default='{arch}-seed{seed}-fold1')
    p.add_argument('--checkpoint', default='fitted.npz')
    p.add_argument('--first', type=int, default=1499)
    p.add_argument('--last', type=int, default=1598)
    p.add_argument('--capacity', type=int, default=64)
    p.add_argument('--stream-days', action='store_true',
                   help='keep days in host RAM and stage one at a time, so the '
                        'window length does not compete with the backward pass for HBM')
    p.add_argument('--secret', type=int, default=0)
    p.add_argument('--pass-cap', type=float, default=2.0)
    p.add_argument('--wall-limit-s', type=float, default=None)
    p.add_argument('--source-cap', type=int, default=SOURCE_CHARACTER_CAP)
    p.add_argument('--diagnostics', action='store_true',
                   help='default for requests that do not say: also forecast each day with '
                        'the pre-update weights, and yesterday with the post-update weights')
    p.add_argument('--calibration', type=Path)
    p.add_argument('--socket', required=True)
    p.add_argument('--record-dir', type=Path)
    p.add_argument('--metrics-file', type=Path,
                   help='append one compact JSON row per grade, for pass-mix and '
                        'cost monitoring from the first step')
    args = p.parse_args()

    started = time.time()
    stats = np.load(args.normalization)
    store = DayStore(args.data, stats, args.first, args.last, args.capacity,
                     resident=not args.stream_days)
    workers, loaded = build_workers(args.ckpt, args.pattern, args.capacity,
                                    args.secret, args.pass_cap, args.checkpoint)
    compile_s = sum(w.precompile(store.arrays(args.first)) for w in workers.values())
    state = {'store': store, 'workers': workers, 'secret': args.secret,
             'pass_cap': args.pass_cap, 'wall_limit_s': args.wall_limit_s,
             'source_cap': args.source_cap, 'diagnostics': args.diagnostics,
             'first': args.first, 'last': args.last,
             'chip': os.environ.get('TPU_VISIBLE_CHIPS'),
             'calibration': json.loads(args.calibration.read_text())
             if args.calibration else None}

    path = args.socket
    if os.path.exists(path):
        os.unlink(path)
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(path)
    os.chmod(path, 0o660)
    listener.listen(16)
    ready = {'event': 'ready', 'socket': path, 'startup_s': time.time() - started,
             'precompile_s': compile_s, 'resident_day_bytes': store.nbytes(), 'days_resident': store.resident,
             'first': args.first, 'last': args.last,
             'checkpoint': args.checkpoint, 'checkpoints': loaded,
             'device_kind': jax.devices()[0].device_kind,
             'jax_version': jax.__version__,
             'calibrated': state['calibration'] is not None}
    print('READY ' + json.dumps(ready), flush=True)

    graded = 0
    while True:
        connection, _ = listener.accept()
        with connection, connection.makefile('rwb', buffering=0) as stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    request = json.loads(line)
                except Exception as exc:
                    stream.write((json.dumps({'status': 'bad_request',
                                              'message': str(exc)}) + '\n').encode())
                    continue
                op = request.get('op')
                if op == 'shutdown':
                    stream.write((json.dumps({'status': 'stopping',
                                              'graded': graded}) + '\n').encode())
                    listener.close(); os.unlink(path); return
                if op == 'ping':
                    stream.write((json.dumps({'status': 'ready', 'graded': graded,
                                              **ready}) + '\n').encode())
                    continue
                try:
                    response = serve_one(request, state)
                except Exception:
                    response = {'status': 'evaluator_error', 'reward': 0.,
                                'traceback': traceback.format_exc()[-3000:]}
                graded += 1
                response['request_id'] = request.get('request_id')
                response['graded'] = graded
                if args.metrics_file:
                    try:
                        args.metrics_file.parent.mkdir(parents=True, exist_ok=True)
                        with open(args.metrics_file, 'a') as fh:
                            fh.write(json.dumps(metrics_line(request, response, state)) + '\n')
                    except Exception:
                        pass        # never fail a grade because metrics could not be written
                if args.record_dir:
                    args.record_dir.mkdir(parents=True, exist_ok=True)
                    name = str(request.get('request_id') or graded).replace('/', '_')
                    (args.record_dir / f'{name}.json').write_text(
                        json.dumps(response.get('record', {}), indent=2) + '\n')
                stream.write((json.dumps(response) + '\n').encode())
                if state.get('abandoned'):
                    # A grade is still running on the chip and cannot be cancelled, so
                    # this process must go. The reply above is already flushed.
                    print('ABANDONED ' + json.dumps(
                        {'event': 'abandoned_grade', 'chip': state['chip'],
                         'request_id': request.get('request_id'),
                         'hard_deadline_s': (state['wall_limit_s'] or 0)
                                            + HARD_DEADLINE_MARGIN_S}), flush=True)
                    stream.flush()
                    connection.close()
                    os._exit(3)


if __name__ == '__main__':
    main()
