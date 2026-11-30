"""Dev test (no MOMO traffic): Inkling sample + grade n children for ONE step-12 parent of a new problem through the
patched inkling_sample (kakeya / ahc). usage: test_newenv_sample.py PROBLEM ENV_TXT TREE_JSON SAMPLER KEY CODE REGISTRY [N]
Runs from a dev dir with the patched inkling_sample.py first on sys.path."""
import asyncio, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inkling_sample as S
problem, env_txt, tree, sampler, key, code, registry = sys.argv[1:8]
n = int(sys.argv[8]) if len(sys.argv) > 8 else 2
S.load_recipe(problem, env_txt, {'CODE_SKYRL': code, 'CODE_DISCOVER': f'{code}/third_party/discover',
                                 'SKYRL_GRADING_REGISTRY': registry})
print('env class:', S._env_class().__name__, '| TTD_ENV', os.environ.get('TTD_ENV'), flush=True)
d = json.load(open(tree))
states = d.get('states') or d.get('pool') or []
states = list(states.values()) if isinstance(states, dict) else states
parent = max((s for s in states if isinstance(s, dict) and s.get('value') is not None), key=lambda s: s['value'])
print(f'parent value {parent["value"]:.6f}; sampling n={n} from {sampler[-40:]} with key {key}', flush=True)
t = time.time()
out = asyncio.run(S.inkling_sample([parent], sampler, key, n))
for i, (code_, value, construction, obs) in enumerate(out[0]):
    print(f'child {i}: value={value} code_chars={len(code_ or "")} obs={str(obs)[:120]!r}', flush=True)
print(f'done in {time.time() - t:.0f}s', flush=True)
os._exit(0)
