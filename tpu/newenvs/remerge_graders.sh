#!/usr/bin/env bash
# Re-merge later COMMITTED work of the grader branches into agent/newenvs, then run their tests.
# Run from the integration worktree (SkyRL-Main-infer-newenvs) on branch agent/newenvs:
#     bash tpu/newenvs/remerge_graders.sh            # merge + test
#     bash tpu/newenvs/remerge_graders.sh --dry-run  # only list the commits that would come in
# Stops at the first conflict (resolve, `git commit`, run again). Never pushes, never touches the grader worktrees.
# Afterwards record the new heads in MERGE_STATUS.md.
set -euo pipefail
BRANCHES=(agent/ahc024-grader agent/kakeya-grader)
cd "$(git rev-parse --show-toplevel)"
[ "$(git branch --show-current)" = agent/newenvs ] || { echo "not on agent/newenvs" >&2; exit 2; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "worktree has uncommitted changes" >&2; exit 2; }
merged=0
for branch in "${BRANCHES[@]}"; do
  new=$(git rev-list --count "HEAD..$branch")
  echo "== $branch $(git rev-parse --short "$branch"): $new new commit(s)"
  git log --oneline "HEAD..$branch"
  if [ "${1:-}" != --dry-run ] && [ "$new" -gt 0 ]; then
    git merge --no-ff -m "Merge $branch ($(git rev-parse --short "$branch")) into agent/newenvs" "$branch"
    merged=1
  fi
done
[ "${1:-}" = --dry-run ] && exit 0
# The graders' own tests plus the shared registration points and the registry.
PYTHONPATH=. uv run --isolated --extra dev --extra jax --extra tinker --extra ray --with-editable third_party/discover \
  pytest -q -p no:cacheprovider tpu/science/tests/test_ahc.py tests/tpu_swarm/test_kakeya_grader.py \
  tests/tpu_swarm/test_kakeya_probe.py tpu/newenvs/tests tests/tpu_swarm/test_native_answer_cue.py
[ "$merged" = 1 ] && echo "merged; update MERGE_STATUS.md with the heads above" || echo "nothing new to merge"
