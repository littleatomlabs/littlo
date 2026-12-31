#!/usr/bin/env bash
# run_once.sh — run a test-split job at most ONCE on this host (2026-12-02).
#
#   bash ~/oi/code/ops/run_once.sh RUN_TAG CMD...        (several words: run as argv, "$@")
#   bash ~/oi/code/ops/run_once.sh RUN_TAG 'CMD STRING'  (one word: a shell command string, eval'd; `oi-aws.sh run --test`
#                                                         passes CMD this way, printf %q-quoted, so `a && b` stays inside)
#
# Why: `oi-aws.sh run` (and the host-side loop runner) re-run CMD up to 5 times on a non-zero exit so that training
# resumes from its checkpoint. For a test-split pass that loop is dangerous: infer_docile writes infer.json last, so a
# crash after test.jsonl was read would start a SECOND test inference unattended, which needs the lead's approval (test-split
# rule). This wrapper makes "once" mechanical:
#   1. It creates the start sentinel $OI_ONCE_DIR/RUN_TAG with `mkdir` (atomic). If it already exists the job is
#      REFUSED: nothing runs, whoever started it, whatever the earlier attempt's outcome.
#   2. It exports OI_TEST_ONCE=RUN_TAG; the test paths (oi.eval.manifest.require_test_once, called by
#      oi.train.infer_docile --split test) refuse to read test data without it and without this sentinel, so a test job
#      launched in plain tmux or by hand is refused too.
#   3. It runs CMD exactly once, records its exit code in the sentinel, and ALWAYS exits 0, so an outer retry loop
#      (`for i in 1..5; do (CMD) && break`) stops after this one attempt even if CMD crashed.
# The sentinel lives in ~/oi/test_once/, outside ~/oi/code, because `oi-aws.sh sync` rsyncs code/ with --delete and
# would otherwise wipe it. A false start consumes the sentinel on purpose: a relaunch needs the project lead's written OK and a deliberate
# `mv ~/oi/test_once/RUN_TAG ~/oi/test_once/RUN_TAG.falsestart-N` on the host (kept as evidence).
set -uo pipefail

TAG=${1:-}
[[ "$TAG" =~ ^[a-z0-9][a-z0-9-]*$ ]] || { echo "usage: run_once.sh RUN_TAG CMD...   (RUN_TAG: [a-z0-9-], got '${TAG}')"; exit 2; }
shift
[[ $# -gt 0 ]] || { echo "usage: run_once.sh RUN_TAG CMD..."; exit 2; }
ONCE=${OI_ONCE_DIR:-$HOME/oi/test_once}
S="$ONCE/$TAG"
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }

mkdir -p "$ONCE"
if ! mkdir "$S" 2>/dev/null; then
  # Refused: exit 0 so the caller's retry loop ends here instead of trying again.
  echo "TEST-ONCE REFUSED $TAG: sentinel $S exists (started $(cat "$S/started" 2>/dev/null | head -1)); a second start needs the project lead's written OK and the sentinel moved aside"
  exit 0
fi
{
  echo "$(ts) host=$(hostname) sha=${OI_GIT_SHA:-unknown} agent=${OI_AGENT:-unknown}"
  echo "cmd: $*"
} > "$S/started"
echo "TEST-ONCE START $TAG $(ts) (single attempt; sentinel $S)"
export OI_TEST_ONCE="$TAG"
if [[ $# -eq 1 ]]; then ( eval "$1" ); else ( "$@" ); fi
rc=$?
echo "$rc $(ts)" > "$S/rc"
echo "TEST-ONCE END $TAG rc=$rc $(ts) (no retry, whatever rc is)"
exit 0
