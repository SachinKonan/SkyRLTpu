#!/usr/bin/env bash
# Trusted AHC grader preparation (no candidate time is charged). Needs .science/ahc-toolchain from the
# pinned science-ahc-<sha>.tar.gz. Verifies every toolchain file, the suites against the repo manifest,
# and one real compile + case + tester run inside the same sandbox the grader uses.
set -euo pipefail
cd "$(dirname "$0")/../.."
root=$(pwd)
mkdir -p .science
exec 9>.science/setup.lock
flock 9
if [ "${SCIENCE_GRADING_ISOLATION:-systemd}" = systemd ]; then
  sudo -n apt-get -o DPkg::Lock::Timeout=600 update -qq
  # binutils (as, ld) and libc6-dev (glibc headers, crt files) come from build-essential.
  sudo -n apt-get -o DPkg::Lock::Timeout=600 install -y -qq bubblewrap build-essential
fi  # no-sudo hosts must already have them
[ -x .science/venv/bin/python ] || {
  "$HOME/.local/bin/uv" --no-config venv --python 3.11.13 .science/venv --allow-existing
  "$HOME/.local/bin/uv" --no-config pip sync --python .science/venv/bin/python tpu/science/requirements-cpu.lock
}
(cd .science/ahc-toolchain && sha256sum --quiet -c MANIFEST.sha256)
.science/venv/bin/python - <<'PY'
import json, os, tempfile, time
from pathlib import Path
from tpu.science import ahc, ahc_resources as res
toolchain = Path('.science/ahc-toolchain').resolve()
for problem in ('ahc024',):
    for suite in res.SUITES:
        ahc.suite(problem, suite, toolchain)  # raises on any digest mismatch
cpus = sorted(os.sched_getaffinity(0))[:3]
with tempfile.TemporaryDirectory(dir='.science') as work:
    result = ahc.evaluate(res.reference_program(), toolchain=toolchain, work=Path(work) / 'w',
                          value=res.contract(slots=2), cpus=cpus, cache=Path(work) / 'cache')
res.check_reference(result)
Path('.science/ahc-ready.json').write_text(json.dumps(dict(time=time.time(), toolchain=res.toolchain_sha256(toolchain),
    seed_mean=result['metrics']['contract']['score'])))
print('AHC grader ready:', result['metrics']['contract']['msg'])
PY
