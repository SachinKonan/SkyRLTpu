#!/usr/bin/env bash
# Regrade the four Kakeya step-0 probe files under farm conditions, so the step-0 table reflects the farm runtime:
# the farm's grading venv (numpy 2.4.6), the campaign bundle's grader (np.trapz alias included), and the host's
# grading core pool (one physical core per grade, sibling idle; admission load recorded per row).
#
# Run ON a Kakeya grading host (a v5p trainer or grading-only farm of the campaign bundle), never on della login nodes:
#     bash regrade_kakeya_probe.sh <code dir> <farm root> <probe dir> <output dir> [workers]
#   code dir   the unpacked campaign bundle on that host (holds tpu/science and third_party/discover)
#   farm root  the profile root (holds .science/venv, the core pool is installed by the runtime)
#   probe dir  holds gemma.jsonl muse.jsonl qwen.jsonl inkling.jsonl (copy rq4-local/newproblems/probe/kakeya/)
#   workers    parallel grades (default 16: leave the farm's own grades room); resumable, rerun to continue
# Then copy <output dir>/summary.md, summary.json, graded.jsonl and runtime.json back and rebuild the step-0 table.
set -euo pipefail
code=${1:?code dir} root=${2:?farm root} probes=${3:?probe dir} out=${4:?output dir} workers=${5:-16}
python="$root/.science/venv/bin/python"
version=$("$python" -c 'import numpy; print(numpy.__version__)')
[ "$version" = 2.4.6 ] || { echo "farm venv numpy is $version, expected 2.4.6" >&2; exit 2; }
for model in gemma muse qwen inkling; do [ -s "$probes/$model.jsonl" ] || { echo "missing $probes/$model.jsonl" >&2; exit 2; }; done
cd "$code"
PYTHONPATH="$code:$code/third_party/discover" "$python" -m tpu.science.tools.probe_grade_kakeya \
  --input "$probes/gemma.jsonl" "$probes/muse.jsonl" "$probes/qwen.jsonl" "$probes/inkling.jsonl" \
  --output "$out" --workers "$workers" --pool
"$python" -m tpu.science.tools.probe_grade_kakeya --summarize "$out" >/dev/null
echo "done: $out/summary.md (numpy $version, core-pool admission)"
