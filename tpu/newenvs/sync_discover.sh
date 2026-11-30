#!/usr/bin/env bash
# Point third_party/discover at the shared discover branch agent/newenvs (a LOCAL repo, not on GitHub yet).
#     bash tpu/newenvs/sync_discover.sh            # fetch + check out the branch head, show the gitlink to commit
#     bash tpu/newenvs/sync_discover.sh <commit>   # a specific commit of that branch
# The shared repo is the train-ink clone's object store (its worktree /scratch/gpfs/ZHUANGL/sk7524/discover-newenvs
# holds the branch). Other trees fetch from it by path; nothing is written to the shared .git/config.
set -euo pipefail
SHARED=${DISCOVER_SHARED_REPO:-/scratch/gpfs/ZHUANGL/sk7524/discover-tinker-inkling}
cd "$(git rev-parse --show-toplevel)"
if [ ! -e third_party/discover/.git ]; then
  git -c protocol.file.allow=always -c submodule.third_party/discover.url="$SHARED" \
    submodule update --init third_party/discover
fi
git -C third_party/discover -c protocol.file.allow=always fetch -q "$SHARED" agent/newenvs
target=${1:-FETCH_HEAD}
git -C third_party/discover checkout -q --detach "$target"
git -C third_party/discover log --oneline -1
git submodule status third_party/discover
echo "commit the gitlink with: git add third_party/discover && git commit"
