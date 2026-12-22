#!/bin/sh
# Shared body of the git hooks: find the project venv, then hand over to
# pre-commit. Called by `pre-commit` and `pre-push` with the hook type.
#
# git runs these through `core.hooksPath` (set by scripts/dev_setup.py), so the
# venv is resolved when the hook runs. Nothing here is an absolute path: a
# baked-in interpreter breaks as soon as the checkout moves or is recreated.
set -eu

hook_type=$1
shift

root=$(git rev-parse --show-toplevel)
venv=$root/.venv

if [ -f "$venv/bin/python" ]; then
	bin=$venv/bin
	python=$bin/python
elif [ -f "$venv/Scripts/python.exe" ]; then
	bin=$venv/Scripts
	python=$bin/python.exe
else
	echo "$hook_type: no .venv in $root. Run: python scripts/dev_setup.py" >&2
	exit 1
fi

# `language: system` hooks call plain `python`, so the venv must come first.
PATH=$bin:$PATH
export PATH

# In a linked worktree git exports GIT_DIR, and every git command the checks run
# would then act on the real repository, even from a test's temporary folder.
unset GIT_DIR GIT_WORK_TREE

exec "$python" -m pre_commit hook-impl \
	--config="$root/.pre-commit-config.yaml" \
	--hook-type="$hook_type" \
	--hook-dir "$root/.githooks" \
	-- "$@"
