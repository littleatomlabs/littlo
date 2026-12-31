#!/bin/bash
# oi-s3-sync — host-side copy of results to S3. Installed as /usr/local/bin/oi-s3-sync by oi-aws.sh (user-data at boot,
# or `oi-aws.sh preflight` on a running host). Kept as its own file so tests can run it with stub aws/curl.
#
#   oi-s3-sync preflight   write a probe object under this instance's prefix, read it back and list the prefix (boot
#                          check: proves PutObject, GetObject and the s3:prefix-scoped ListBucket that every sync needs)
#   oi-s3-sync [reason]    sync ~/oi/{ckpt,code/runs,logs,test_once} to s3://$OI_BUCKET/$OI_AGENT/instances/<instance-id>/,
#                          then re-run with --dryrun: nothing left to upload = verified. The dry-run check covers ckpt,
#                          runs and test_once: logs/ holds live job logs (and this script's own log), which can grow
#                          between the sync and the dry run and would raise a false "pending". A logs/
#                          sync error still fails. A missing directory is skipped, as before.
#
# test_once (2026-12-13): ops/run_once.sh writes the host test sentinels ~/oi/test_once/<run_tag>
# (one test attempt, its exit code). They sat outside the synced paths, so E21-T's test host was
# terminated before they were pulled and they were lost. Added after the three
# existing paths; ckpt, code/runs and logs are synced exactly as before. S3 copy: <instance prefix>/test_once/<run_tag>.
#
# Why it fails loudly (2026-12-11): E17 and the Phase 2 training runs ran with this sync failing for the
# whole run (no instance role). The failure was one quiet line in s3sync.log, the exit code was always 0, and nobody saw
# it until the laptop pull. Now every call:
#   - appends one line with a marker to ~/oi/logs/s3sync.log: S3-PREFLIGHT-OK / S3-VERIFIED, or S3-PREFLIGHT-FAILED /
#     S3-SYNC-FAILED with the reason (no bucket, no aws CLI, no instance role, write/read/sync error, files pending);
#   - overwrites ~/oi/logs/S3-STATUS with "OK|FAILED <utc> <reason-word> <detail>", which `oi-aws.sh status`, `run` and
#     `watch-pull` read from the laptop;
#   - exits 1 on failure (it exited 0 before), so wrappers can print a banner into the job log.
# Config: /etc/oi/s3.env (OI_BUCKET, OI_AGENT), written by user-data. Test hooks: OI_S3_CONF, OI_HOME_DIR, OI_IMDS.
set -u
CONF=${OI_S3_CONF:-/etc/oi/s3.env}
# shellcheck disable=SC1090
[ -f "$CONF" ] && . "$CONF"
B=${OI_BUCKET:-}
A=${OI_AGENT:-}
H=${OI_HOME_DIR:-/home/ubuntu/oi}
IMDS=${OI_IMDS:-http://169.254.169.254}
L=$H/logs/s3sync.log
ST=$H/logs/S3-STATUS
WHY=${1:-manual}
MODE=sync
[ "$WHY" = preflight ] && MODE=preflight
mkdir -p "$H/logs" 2>/dev/null
# If logs/ or its files can't be written (e.g. left root-owned), fail() couldn't record anything: say so on stderr.
if [ ! -w "$H/logs" ] || { [ -e "$L" ] && [ ! -w "$L" ]; } || { [ -e "$ST" ] && [ ! -w "$ST" ]; }; then
  echo "!!! S3-SYNC-FAILED: cannot write $H/logs as $(id -un) ($(ls -ld "$H/logs" 2>&1)); fix: sudo chown -R ubuntu:ubuntu $H, then oi-aws.sh preflight" >&2
  exit 1
fi

ts() { date -u +%FT%TZ; }
# own: as root (boot, shutdown hook) hand ~/oi and logs/ back to ubuntu, whose jobs append to them. A failed chown is
# loud, not `|| true` (an E20 host, 2026-12-11: root-owned files there broke later syncs).
own() {
  [ "$(id -u)" = 0 ] || return 0
  { chown ubuntu:ubuntu "$H" && chown -R ubuntu:ubuntu "$H/logs"; } 2>/dev/null && return 0
  echo "$(ts) $WHY S3-OWNER-FAILED could not chown $H to ubuntu: jobs cannot write logs/S3-STATUS" >> "$L"
  echo "!!! S3-OWNER-FAILED: could not chown $H to ubuntu; run: sudo chown -R ubuntu:ubuntu $H" >&2
}
fail() {  # fail DETAIL: marker line, FAILED status, banner on stderr, exit 1
  local m=S3-SYNC-FAILED
  [ "$MODE" = preflight ] && m=S3-PREFLIGHT-FAILED
  echo "$(ts) $WHY $m $1" >> "$L"
  echo "FAILED $(ts) $WHY $1" > "$ST"
  echo "!!! $m: $1 (results are NOT being saved to S3; ask the project owner to give the instance an S3 role in the AWS console)" >&2
  own
  exit 1
}
ok() {  # ok MARKER DETAIL
  echo "$(ts) $WHY $1 $2" >> "$L"
  echo "OK $(ts) $WHY $2" > "$ST"
  own
  exit 0
}

[ -n "$B" ] || fail "no bucket configured (OI_BUCKET was empty at launch)"
[ -n "$A" ] || fail "no agent id configured (OI_AGENT)"
command -v aws > /dev/null || fail "aws CLI not installed (run oi-aws.sh bootstrap, then oi-aws.sh preflight)"
T=$(curl -s -X PUT "$IMDS/latest/api/token" -H 'X-aws-ec2-metadata-token-ttl-seconds: 60')
IID=$(curl -s -H "X-aws-ec2-metadata-token: $T" "$IMDS/latest/meta-data/instance-id")
[ -n "$IID" ] || fail "instance id not readable from the metadata service"
# A missing role is the E17/train failure: say so directly instead of waiting for aws to time out on credentials.
ROLE=$(curl -sf -H "X-aws-ec2-metadata-token: $T" "$IMDS/latest/meta-data/iam/security-credentials/" 2>/dev/null)
[ -n "$ROLE" ] || fail "no instance role attached (ask the project owner to create one in the AWS console, then set OI_INSTANCE_PROFILE)"
P=s3://$B/$A/instances/$IID

if [ "$MODE" = preflight ]; then
  TOK="oi-preflight $IID $(ts) $$"
  echo "$TOK" | aws s3 cp - "$P/preflight.txt" --only-show-errors >> "$L" 2>&1 \
    || fail "write of $P/preflight.txt failed (role $ROLE: policy or bucket?)"
  GOT=$(aws s3 cp "$P/preflight.txt" - 2>> "$L")
  [ "$GOT" = "$TOK" ] || fail "read-back of $P/preflight.txt did not match (role $ROLE)"
  # Every `aws s3 sync` lists the destination first (s3:ListBucket, scoped by s3:prefix in policy A1). Put and Get alone
  # would pass with a wrong List statement and then every sync would fail, so list here too.
  LS=$(aws s3 ls "$P/" 2>> "$L") || fail "list of $P/ failed (role $ROLE: s3:ListBucket / s3:prefix in policy A1?)"
  case "$LS" in *preflight.txt*) ;; *) fail "list of $P/ did not show preflight.txt (role $ROLE)" ;; esac
  ok S3-PREFLIGHT-OK "$P/ role=$ROLE"
fi

bad=""
for d in ckpt code/runs logs test_once; do  # test_once: see the header
  [ -d "$H/$d" ] || continue
  aws s3 sync "$H/$d" "$P/${d#code/}" --only-show-errors >> "$L" 2>&1 || bad="$bad sync-error:$d"
  [ "$d" = logs ] && continue  # live logs grow during the check; see the header
  [ -n "$(aws s3 sync "$H/$d" "$P/${d#code/}" --dryrun 2>&1)" ] && bad="$bad pending:$d"
done
[ -z "$bad" ] || fail "${bad# } (to $P/)"
ok S3-VERIFIED "$P/"
