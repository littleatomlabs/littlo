#!/usr/bin/env bash
# e19_stage_data.sh — copy E19's FATURA2 inputs to ONE GPU host by an ALLOWLIST and verify them there.
# Why (a must before the E19 GPU launch): a shared data folder could let test rows reach
# a host's sync path. Here:
#   - the train/dev export (data/train-e19/) and the guarded test export (data/train-e19-test/, oi.train.fatura_io) are
#     separate folders;
#   - this script copies ONLY train.jsonl, dev.jsonl and export.json to ~/oi/data/train-e19/ on the host, and checks
#     with `test ! -e` that no test file is there, before and after the copy (the pattern of the earlier staging scripts);
#   - `--test <tag>` (only for A-v1-f's single guarded pass) ALSO copies test.jsonl + test_export.json into the separate
#     ~/oi/data/train-e19-test/, after checking the receipt runs/test_guard/<tag>.json and that the test export was made
#     under that tag. Without --test nothing of the test split is copied.
# Every local check runs before any ssh; every copied file's sha256 is compared laptop vs host.
# Usage: scripts/e19_stage_data.sh <ip> [--test <tag>]   (env E19_DATA_ROOT overrides <project>/data, for tests)
set -euo pipefail
IP=${1:?ip}; TEST_TAG=""
[[ "${2:-}" == "--test" ]] && TEST_TAG=${3:?--test needs the test-guard tag}
HERE=$(cd "$(dirname "$0")/.." && pwd)
if [[ -n "${E19_DATA_ROOT:-}" ]]; then DATA=$E19_DATA_ROOT; else
  ROOT=$HERE; while [[ "$ROOT" != / && ! -f "$ROOT/CLAUDE.md" ]]; do ROOT=$(dirname "$ROOT"); done; DATA=$ROOT/data; fi
EXP=$DATA/train-e19; TEXP=$DATA/train-e19-test
ALLOW=(train.jsonl dev.jsonl export.json)
fail() { echo "refusing: $*"; exit 1; }
# --- local checks (no ssh yet)
for f in "${ALLOW[@]}"; do [[ -f "$EXP/$f" ]] || fail "missing $EXP/$f (run: python -m oi.train.fatura_io export)"; done
for f in test.jsonl test_export.json; do [[ ! -e "$EXP/$f" ]] || fail "$EXP/$f exists: test files must live in $TEXP"; done
if [[ -n "$TEST_TAG" ]]; then
  [[ -f "$HERE/runs/test_guard/$TEST_TAG.json" ]] || fail "no receipt runs/test_guard/$TEST_TAG.json"
  [[ -f "$TEXP/test.jsonl" && -f "$TEXP/test_export.json" ]] || fail "no test export in $TEXP"
  grep -q "\"run_tag\": \"$TEST_TAG\"" "$TEXP/test_export.json" || fail "test export not made under $TEST_TAG"
  for f in "${ALLOW[@]}"; do [[ ! -e "$TEXP/$f" ]] || fail "$TEXP/$f exists: the test folder holds only the test export"; done
fi
# --- host
SSH=(ssh -i "$HOME/.ssh/your-key-pair.pem" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15)
NOTEST='test ! -e ~/oi/data/train-e19/test.jsonl && test ! -e ~/oi/data/train-e19/test_export.json'
"${SSH[@]}" "ubuntu@$IP" "mkdir -p ~/oi/data/train-e19 && $NOTEST" || fail "host ~/oi/data/train-e19 holds test files"
rsync -az -e "${SSH[*]}" "${ALLOW[@]/#/$EXP/}" "ubuntu@$IP:oi/data/train-e19/"
"${SSH[@]}" "ubuntu@$IP" "$NOTEST && cd ~/oi/data/train-e19 && sha256sum ${ALLOW[*]}" > "${TMPDIR:-/tmp}/e19_host_sha.$$"
(cd "$EXP" && shasum -a 256 "${ALLOW[@]}") | diff - "${TMPDIR:-/tmp}/e19_host_sha.$$" || fail "sha256 differs laptop vs host"
if [[ -n "$TEST_TAG" ]]; then
  "${SSH[@]}" "ubuntu@$IP" 'mkdir -p ~/oi/data/train-e19-test'
  rsync -az -e "${SSH[*]}" "$TEXP/test.jsonl" "$TEXP/test_export.json" "ubuntu@$IP:oi/data/train-e19-test/"
  "${SSH[@]}" "ubuntu@$IP" "$NOTEST && cd ~/oi/data/train-e19-test && sha256sum test.jsonl test_export.json" > "${TMPDIR:-/tmp}/e19_host_tsha.$$"
  (cd "$TEXP" && shasum -a 256 test.jsonl test_export.json) | diff - "${TMPDIR:-/tmp}/e19_host_tsha.$$" || fail "test sha256 differs"
fi
rm -f "${TMPDIR:-/tmp}/e19_host_sha.$$" "${TMPDIR:-/tmp}/e19_host_tsha.$$"
echo "stage-ok $IP${TEST_TAG:+ (+ test export $TEST_TAG)}"
