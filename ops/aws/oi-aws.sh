#!/usr/bin/env bash
# oi-aws.sh — GPU runs on AWS for the Littlo experiments, adapted from an earlier internal runner script.
#
#   oi-aws.sh --agent <id> launch [TYPE]      key pair + SSH-only SG (your IP) if missing; start ONE GPU instance
#   oi-aws.sh --agent <id> status             this agent's instances only (tags Project=owned-intel, Agent=<id>) + each
#                                             host's S3 state; exit 1 if any host's S3 check is not OK
#   oi-aws.sh --agent <id> allow-ip           add your current public IP to the SSH rule
#   oi-aws.sh --agent <id> ssh-rules          list the project SG's port-22 CIDRs and mark this laptop's current IP
#   oi-aws.sh --agent <id> revoke-stale-ip [--keep IP] [--yes]   print the plan; with --yes remove every port-22 /32 but the current IP
#   oi-aws.sh --agent <id> bootstrap          apt (tmux rsync awscli), uv installer, Python 3.13 on EVERY running host of the
#                                             agent; OI_HOST=<instance-id> bootstraps that one only (use it when a job runs)
#   oi-aws.sh --agent <id> sync               rsync code/ (+ data/cord; never configs/private-never-synced.jsonl; + OI_SYNC_EXCLUDE paths), stamp the git sha, uv sync on EVERY running host of
#                                             the agent; OI_HOST=<instance-id> syncs that one only (use it when a job runs)
#   oi-aws.sh --agent <id> run TAG CMD...     run CMD in tmux session TAG, logging to ~/oi/logs/TAG.log; resumable
#   oi-aws.sh --agent <id> run --test RUN_TAG TAG CMD...   test-split job: one host, ONE attempt (ops/run_once.sh), no retry
#   oi-aws.sh --agent <id> tail TAG           tail -f that log (live); `tail TAG-s3` = its checkpoint sidecar's log
#   oi-aws.sh --agent <id> sidecar TAG        start ONLY the checkpoint S3 sidecar (tmux TAG-s3) for a running job
#   oi-aws.sh --agent <id> pull               copy runs/ back, VERIFY sha256 of every file, write a verified-pull marker
#   oi-aws.sh --agent <id> watch-pull [SEC]   pull + verify every SEC s (default 300) until no instance is left
#   oi-aws.sh --agent <id> preflight          install the host S3 script + run the S3 write/read check now (exit 1 if not OK)
#   oi-aws.sh --agent <id> s3sync             push instance ckpt/runs/logs to s3://$OI_BUCKET/<id>/ (needs the role)
#   oi-aws.sh --agent <id> teardown           terminate ONLY instances tagged Agent=<id>; refuses an instance whose
#                                             results are not pulled+verified (OI_FORCE_TEARDOWN=1 overrides, logged)
#
# Safety (the project's compute rules): every instance carries Project=owned-intel + Agent=<id>, auto-terminates after
# MAX_HOURS via `shutdown -h` in user-data, and instance-initiated-shutdown-behavior=terminate. status/teardown filter
# on BOTH tags, so one agent can never touch another's machines. Writes to S3 only under s3://$OI_BUCKET/<id>/.
# Jobs survive a dropped session: they run inside tmux, checkpoint locally, sync to S3 and auto-resume (see `run`:
# the command is re-run by a loop wrapper that passes --resume semantics through OI_RESUME=1).
# `DRY_RUN=1` prints aws commands instead of running them (tests/CI); every host-touching subcommand prints a summary only.
#
# Phase 2 additions (2026-12-02; E04 results lost to timers, every E04 manifest git_sha unknown):
# - OI_INSTANCE_PROFILE (env or ~/.config/owned-intel/env): `launch` attaches this IAM instance profile. With it, the
#   instance syncs ~/oi/{ckpt,code/runs,logs,test_once} to s3://$OI_BUCKET/<id>/instances/<instance-id>/ after every run attempt
#   AND from a systemd stop hook that runs on every shutdown, including the auto-terminate timer. Without it (role not yet
#   created by the lead in the AWS console) that sync just logs a warning and the laptop pull is the copy.
# - `sync` stamps `git rev-parse HEAD` into ~/oi/code/.oi_git_sha and refuses a dirty tree (OI_ALLOW_DIRTY=1 stamps
#   "<sha>-dirty", which the manifest writer refuses for ledger runs); `run` exports OI_GIT_SHA from the stamp.
# - `pull` verifies sha256 of every remote runs/ file against the local copy; `teardown` refuses an instance without a
#   verified pull covering its newest result file. The laptop pull stays the second copy even when S3 sync works.
# test-split jobs never go through the 5-try loop. They need
#   `run --test RUN_TAG` (receipt on the laptop AND on the host with the same sha256, exactly one instance,
#   laptop + host sentinels, ops/run_once.sh); plain `run` refuses a test-like CMD; every `run` refuses a laptop path.
# S3 failure is loud and early. `launch`
#   refuses without OI_INSTANCE_PROFILE (OI_ALLOW_NO_S3=1 + OI_ALLOW_NO_S3_WHY overrides, loudly and logged, ONLY with the lead's explicit OK); user-data runs a boot write/read preflight
#   (ops/aws/host/oi-s3-sync.sh) into ~/oi/logs/S3-STATUS; `status` prints it and exits 1 if not OK; `run` refuses to
#   start a job unless it is OK; job logs get "!!! S3-SYNC-FAILED" lines; `watch-pull` prints a banner. Running jobs are
#   never stopped by a failed sync.
# One chosen host (2026-12-11):
#   OI_HOST=<instance-id> makes `run`, `tail`, `status` (and `sidecar`, `sync`, `bootstrap`) act on that ONE instance. It is
#   matched inside the same own-agent filter (Project=owned-intel + Agent=<id>, running), so another agent's instance is never even listed:
#   it is refused like a missing one. Every other subcommand refuses OI_HOST, so `teardown`/`pull` never
#   silently act on all hosts when the caller meant one. Unset = unchanged. `run --test` refuses OI_HOST (
#   M1): its one-host rule must count the WHOLE own fleet, else two checkouts could start one test on two hosts.
# Laptop test sentinel: ~/.oi/test_once/<agent>/<run_tag>, guard state, never deleted. The only
#   known bypass is launching with a different HOME: NEVER do that. A relaunch needs OI_TEST_RELAUNCH (see below).
# allow-ip only ever adds, so old laptop IPs stayed open on port 22. ssh-rules shows them;
#   revoke-stale-ip removes every port-22 /32 except this laptop's current one. Both act ONLY on the one project SG
#   (see project_sg) and never on another group. The SG is shared by all agents: run revoke-stale-ip only with the project lead's written OK.
# plain `run` also starts tmux TAG-s3, a sidecar that copies the
#   newest complete checkpoint to s3://$OI_BUCKET/<id>/TAG/ while the job runs, once it has been the newest for one poll
#   (a checkpoint replaced sooner is skipped; a host lost mid-attempt used to keep none of that attempt's checkpoints on
#   S3). It reads files only, writes "!!! S3-SYNC-FAILED" into the job log on a failed copy and retries, and stops on the
#   job's own DONE line. `sidecar TAG` starts it alone. The attempt-end and final syncs still copy everything on disk;
#   `run --test` gets no sidecar. `run` exits 1 also when a job started but its sidecar did not (the !!! line says so).
# `run` exits 1, with a "!!!" line, when a job did not start on one
#   or more hosts, or no host list came back (none running, or describe failed); before, it exited 0. Plain run goes on
#   to the next host; --test stops. After a failed --test start the laptop sentinel and `launched` line stay, so a retry
#   is refused: check the host (`tail TAG`; ~/oi/test_once/RUN_TAG there = run_once.sh ran, e.g. ssh dropped after the
#   start), tell the project lead, and relaunch only per the relaunch rule: OI_TEST_RELAUNCH='<why>', the project lead's written OK, nothing scored.
# `sync` honours OI_HOST. Without
#   it, sync still updates EVERY running host of the agent, swapping the code under any job running there: use OI_HOST
#   then. sync prints its target hosts first; DRY_RUN=1 prints them and syncs nothing. No new refusal (that needs the lead).
# `bootstrap` honours OI_HOST the
#   same way. Without it, bootstrap still re-runs apt and the uv installer on EVERY running host (rewriting ~/.local/bin/uv
#   under any job there). It lists its targets first; DRY_RUN=1 prints them and touches nothing. Exit codes unchanged.
set -euo pipefail

AGENT=""
if [[ "${1:-}" == "--agent" ]]; then AGENT=${2:?--agent needs an id}; shift 2; fi
[[ -n "$AGENT" ]] || { sed -n 2,76p "$0"; exit 1; }
[[ "$AGENT" =~ ^[a-z][a-z0-9-]*$ ]] || { echo "bad agent id: $AGENT"; exit 1; }

PROFILE=${OI_AWS_PROFILE:-default}
REGION=${OI_AWS_REGION:-us-east-1}
TYPE_DEFAULT=${OI_INSTANCE_TYPE:-g5.xlarge}
MAX_HOURS=${OI_MAX_HOURS:-8}
BUCKET=${OI_BUCKET:-}                       # set once WP3 creates the bucket (also written to ~/.config/owned-intel/env)
[[ -z "$BUCKET" && -f "$HOME/.config/owned-intel/env" ]] && BUCKET=$(grep '^OI_BUCKET=' "$HOME/.config/owned-intel/env" | cut -d= -f2)
PROFILE_ARN_NAME=${OI_INSTANCE_PROFILE:-}       # IAM instance profile for S3 sync (the lead creates it in the AWS console)
[[ -z "$PROFILE_ARN_NAME" && -f "$HOME/.config/owned-intel/env" ]] && PROFILE_ARN_NAME=$(grep '^OI_INSTANCE_PROFILE=' "$HOME/.config/owned-intel/env" | cut -d= -f2 || true)
KEY=your-key-pair
PEM=$HOME/.ssh/$KEY.pem
SG_NAME=owned-intel-ssh
SG_DESC="Owned Intelligence SSH only"           # launch's description for it; project_sg checks it (the real SG is untagged)
HERE=$(cd "$(dirname "$0")/../.." && pwd)    # code/ (or worktree root)
DRY=${DRY_RUN:-0}
PULLED=$HERE/runs/.pulled                    # verified-pull markers, one per instance id (gitignored)
ONCE_DIR=$HOME/.oi/test_once/$AGENT          # laptop test-launch sentinels, shared by ALL checkouts

a() { if [[ $DRY == 1 ]]; then echo "aws --profile $PROFILE --region $REGION $*"; else aws --profile "$PROFILE" --region "$REGION" "$@"; fi; }
F=(Name=tag:Project,Values=owned-intel "Name=tag:Agent,Values=$AGENT")        # own-agent filter, always applied
ONE=${OI_HOST:-}                             # one chosen instance (run/tail/status/sidecar/sync; checked below)
[[ -z "$ONE" || "$ONE" =~ ^i-[0-9a-f]{8,17}$ ]] || { echo "bad OI_HOST: $ONE (expected an instance id like i-0123456789abcdef0)"; exit 1; }
[[ -n "$ONE" ]] && F+=("Name=instance-id,Values=$ONE")                         # narrows the own-agent filter, never widens it
hosts() { a ec2 describe-instances --filters "${F[@]}" Name=instance-state-name,Values=running \
          --query 'Reservations[].Instances[].[Tags[?Key==`Name`]|[0].Value,PublicIpAddress,InstanceId]' --output text | sort; }
SSH_OPTS=(-i "$PEM" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15)
on() { ssh -n "${SSH_OPTS[@]}" "ubuntu@$1" "${@:2}"; }

# user_data: the instance's first-boot script. (1) the auto-terminate timer (unchanged); (2) /etc/oi/s3.env + the host
# sync script ops/aws/host/oi-s3-sync.sh as /usr/local/bin/oi-s3-sync (copies ~/oi/{ckpt,code/runs,logs,test_once} to
# s3://$BUCKET/$AGENT/instances/<instance-id>/, verifies with --dryrun, exits 1 + S3-STATUS FAILED on any failure);
# (3) a systemd unit whose ExecStop runs that sync on every shutdown, so the timer cannot destroy results never copied;
# (4): a BOOT PREFLIGHT (write + read back a probe object, 3 tries) whose result is in ~/oi/logs/S3-STATUS,
# s3sync.log and, if it failed, /etc/motd. A failed preflight does not stop the instance (bootstrap + `preflight` can
# fix a missing CLI), but `run` refuses to start a job until S3-STATUS says OK (see `run`).
HOST_SYNC=$HERE/ops/aws/host/oi-s3-sync.sh
user_data() {
  cat <<UD
#!/bin/bash
mkdir -p /etc/oi
# ~/oi belongs to ubuntu, not root (user-data runs as root; see the ownership check at the end)
install -d -o ubuntu -g ubuntu -m 755 /home/ubuntu/oi /home/ubuntu/oi/logs
printf 'OI_BUCKET=%s\nOI_AGENT=%s\n' '$BUCKET' '$AGENT' > /etc/oi/s3.env
cat > /usr/local/bin/oi-s3-sync <<'OI_HOST_SYNC_EOF'
$(cat "$HOST_SYNC")
OI_HOST_SYNC_EOF
chmod 755 /usr/local/bin/oi-s3-sync
cat > /etc/systemd/system/oi-s3-final.service <<'UNIT'
[Unit]
Description=Owned Intelligence: final S3 sync of results before any shutdown
Wants=network-online.target
After=network-online.target
[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/bin/true
ExecStop=/usr/local/bin/oi-s3-sync shutdown
TimeoutStopSec=900
[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload && systemctl enable --now oi-s3-final.service
shutdown -h +$((MAX_HOURS * 60))
# (a for loop's status is that of its last command, the sleep, so success is tracked; found by the 2026-12-11 smoke)
oi_ok=0; for i in 1 2 3; do /usr/local/bin/oi-s3-sync preflight && { oi_ok=1; break; }; sleep 10; done
[ \$oi_ok = 1 ] || echo '!!! OI S3 PREFLIGHT FAILED: results are NOT saved to S3 (cat ~/oi/logs/S3-STATUS; ask the project owner to give the instance an S3 role in the AWS console)' >> /etc/motd
# ~/oi must belong to ubuntu: bootstrap, jobs and the run-wrapper syncs run as ubuntu, but this script and the preflight
# above run as root. Chown after the preflight and CHECK it; a failure is loud (motd + S3-STATUS FAILED, which makes
# status exit 1 and run refuse). Found on an E20 stage-0 host 2026-12-11: a root-owned ~/oi made the sync fail
# until a manual chown.
OI_U=ubuntu; OI_H=/home/ubuntu/oi
chown -R \$OI_U:\$OI_U \$OI_H; oi_bad=\$(find \$OI_H ! -user \$OI_U 2>&1 | head -3 | tr '\n' ' ')
if [ -n "\$oi_bad" ]; then
  echo "!!! OI: ~/oi is not owned by \$OI_U (\$oi_bad): results cannot be written or synced; sudo chown -R \$OI_U:\$OI_U ~/oi, then oi-aws.sh preflight" >> /etc/motd
  echo "FAILED \$(date -u +%FT%TZ) boot ~/oi not owned by \$OI_U: \$oi_bad" > \$OI_H/logs/S3-STATUS
fi
UD
}

# s3_state IP: the host's ~/oi/logs/S3-STATUS line ("OK ..." / "FAILED ..."), "UNKNOWN ..." if absent, "UNREACHABLE".
s3_state() {
  local v
  v=$(on "$1" 'cat ~/oi/logs/S3-STATUS 2>/dev/null || echo "UNKNOWN no S3-STATUS (host predates the S3 status check, or no check ran): run oi-aws.sh preflight"' 2>/dev/null) \
    || { echo "UNREACHABLE ssh failed"; return; }
  echo "${v:-UNKNOWN empty S3-STATUS}"
}

# no_s3_override ACTION TARGET: 0 if the operator overrides a missing/failed S3 check, else 1. Needs OI_ALLOW_NO_S3=1
# AND OI_ALLOW_NO_S3_WHY='<the lead's OK: when/where>' (rule since 2026-12-11: never without the project lead's explicit OK).
# Every use is appended to runs/.s3_override.log on the laptop, so it can be audited afterwards.
no_s3_override() {
  [[ "${OI_ALLOW_NO_S3:-0}" == 1 ]] || return 1
  if [[ -z "${OI_ALLOW_NO_S3_WHY:-}" ]]; then
    echo "OI_ALLOW_NO_S3=1 also needs OI_ALLOW_NO_S3_WHY='<the lead's OK: when/where>' (logged to runs/.s3_override.log)"; return 1
  fi
  mkdir -p "$HERE/runs"
  echo "$(date +%FT%T%z) agent=$AGENT action=$1 target=$2 why=$OI_ALLOW_NO_S3_WHY" >> "$HERE/runs/.s3_override.log"
  echo "!!! OI_ALLOW_NO_S3=1 ($1 on $2) logged to runs/.s3_override.log: $OI_ALLOW_NO_S3_WHY"
}

# remote_sums IP: "sha256  relpath" for every file under ~/oi/code/runs/{manifests,outputs} (sorted)
remote_sums() { on "$1" 'cd ~/oi/code/runs 2>/dev/null && find manifests outputs test_guard -type f -exec sha256sum {} + 2>/dev/null | sort -k2' || true; }
# local_sum FILE: sha256 of a local file (macOS shasum / Linux sha256sum)
local_sum() { if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }
# remote_newest IP: epoch seconds of the newest file under ~/oi/code/runs (0 if none)
# (prints ERR if the host cannot be reached: then nothing can be verified and teardown refuses)
remote_newest() { local v; v=$(on "$1" 'find ~/oi/code/runs -type f -printf "%T@\n" 2>/dev/null | sort -n | tail -1 | cut -d. -f1' 2>/dev/null) || { echo ERR; return; }; echo "${v:-0}"; }

# pull_one NAME IP IID: copy runs back and verify every file by sha256. Exit 0 only if all files match.
# Where files land (unchanged from Phase 1): manifests -> runs/manifests/ (never overwritten), outputs -> runs/aws/<name>/
# (now runs/aws/<name>/<iid>/ so two instances of one agent cannot overwrite each other).
pull_one() {
  local name=$1 ip=$2 iid=$3 newest bad=0 n=0 sum rel loc
  newest=$(remote_newest "$ip")
  [[ "$newest" == ERR ]] && { echo "NOT VERIFIED $iid ($name $ip): host unreachable"; return 1; }
  mkdir -p "$HERE/runs/manifests" "$HERE/runs/aws/$name/$iid" "$HERE/runs/test_guard" "$PULLED"
  rsync -az --ignore-existing -e "ssh ${SSH_OPTS[*]}" "ubuntu@$ip:oi/code/runs/manifests/" "$HERE/runs/manifests/" 2>/dev/null || true
  rsync -az -e "ssh ${SSH_OPTS[*]}" "ubuntu@$ip:oi/code/runs/outputs/" "$HERE/runs/aws/$name/$iid/" 2>/dev/null || true
  while read -r sum rel; do
    [[ -z "$rel" ]] && continue
    case "$rel" in
      manifests/*|test_guard/*) loc=$HERE/runs/$rel ;;
      outputs/*) loc=$HERE/runs/aws/$name/$iid/${rel#outputs/} ;;
    esac
    n=$((n+1))
    if [[ ! -f "$loc" ]]; then echo "MISSING  $rel"; bad=1
    elif [[ "$(local_sum "$loc")" != "$sum" ]]; then echo "MISMATCH $rel (local copy differs; manifests are never overwritten)"; bad=1; fi
  done < <(remote_sums "$ip")
  if [[ $bad == 0 ]]; then
    printf 'pulled_at=%s\nremote_newest=%s\nfiles=%s\nhost=%s\n' "$(date +%s)" "$newest" "$n" "$ip" > "$PULLED/$iid"
    echo "VERIFIED $iid ($name $ip): $n files, sha256 match -> $HERE/runs/{manifests,aws/$name/$iid}"
  else
    echo "NOT VERIFIED $iid ($name $ip): see lines above"; return 1
  fi
}

# pulled_ok IID IP: 0 if a verified-pull marker exists that covers the instance's newest runs/ file
pulled_ok() {
  local m=$PULLED/$1 newest have
  [[ -f "$m" ]] || return 1
  newest=$(remote_newest "$2")
  have=$(grep '^remote_newest=' "$m" | cut -d= -f2)
  [[ "$newest" != ERR && -n "$have" && "$newest" -le "$have" ]]
}

# Laptop test-launch sentinels. Before, each checkout had its own runs/.test_once/<RUN_TAG> (under
# $HERE, gitignored), so checkout X could launch a test on host A and checkout Y later launch it again on a fresh host B.
# New launches write ONE place per agent, ~/.oi/test_once/<agent>/<RUN_TAG>: every checkout on this laptop shares it,
# it needs no new project folder and no cloud call (an S3 marker would depend on the very S3 access found
# broken), and mkdir is atomic. A RUN_TAG names one project-wide test pass, so ANY agent's sentinel blocks it, and so does
# every old per-checkout sentinel that still exists: they are read, never moved or deleted.
# old_once TAG: old sentinels in this checkout, every `git worktree` of this repo, <project>/code and <project>/worktrees/*.
old_once() {
  local proj d
  proj=$(cd "$HERE" && while [[ ! -f CLAUDE.md && $PWD != / ]]; do cd ..; done; pwd)
  { echo "$HERE"; git -C "$HERE" worktree list --porcelain 2>/dev/null | sed -n 's/^worktree //p' || true
    if [[ -f "$proj/CLAUDE.md" ]]; then echo "$proj/code"; for d in "$proj"/worktrees/*/; do echo "${d%/}"; done; fi
  } | sort -u | while IFS= read -r d; do if [[ -e "$d/runs/.test_once/$1" ]]; then echo "$d/runs/.test_once/$1"; fi; done
  return 0
}
# seen_once TAG: every existing sentinel for TAG: the shared one of any agent, then the old per-checkout ones.
seen_once() {
  local f
  for f in "$HOME"/.oi/test_once/*/"$1"; do if [[ -e "$f" ]]; then echo "$f"; fi; done
  old_once "$1"
}

# the project SSH security group, found by name. It must be exactly ONE group and carry launch's description.
# If it has ANY tags, Project=owned-intel is required (no falling back to the description once tagged).
# The real group was tagged Project=owned-intel on 2026-12-11 (the project lead's OK); launch tags a new one on create.
project_sg() {
  local out n id desc proj ntags
  out=$(a ec2 describe-security-groups --filters "Name=group-name,Values=$SG_NAME" \
        --query 'SecurityGroups[].[GroupId,Description,Tags[?Key==`Project`]|[0].Value,length(not_null(Tags,`[]`))]' --output text) || return 1
  n=$(grep -c . <<< "$out" || true)
  [[ "$n" == 1 ]] || { echo "refusing: expected exactly one security group named $SG_NAME, found $n" >&2; return 1; }
  IFS=$'\t' read -r id desc proj ntags <<< "$out"
  [[ "$id" =~ ^sg-[0-9a-f]+$ && "$desc" == "$SG_DESC" ]] || { echo "refusing: $SG_NAME ($id) is not the group launch created (description '$desc')" >&2; return 1; }
  [[ "$ntags" =~ ^[0-9]+$ ]] || { echo "refusing: could not read $SG_NAME ($id)'s tags" >&2; return 1; }
  if [[ "$ntags" != 0 && "$proj" != owned-intel ]]; then echo "refusing: $SG_NAME ($id) has tags but Project=$proj, not owned-intel" >&2; return 1; fi
  echo "$id"
}
# my_ip: this laptop's public IPv4. Refuses (exit 1) rather than guess: with no current IP, revoke would remove them all.
my_ip() {
  local ip; ip=$(curl -s --max-time 10 https://checkip.amazonaws.com || true); ip=${ip//[[:space:]]/}
  [[ "$ip" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]] || { echo "refusing: could not read this laptop's public IP (got '$ip')" >&2; return 1; }
  echo "$ip"
}
# ssh_cidrs SG: the IPv4 CIDRs of the group's tcp 22-22 ingress rules, one per line
ssh_cidrs() {
  a ec2 describe-security-groups --group-ids "$1" \
    --query 'SecurityGroups[0].IpPermissions[?IpProtocol==`tcp` && FromPort==`22` && ToPort==`22`].IpRanges[].CidrIp' --output text | tr '\t' '\n' | grep . || true
}

# Per-checkpoint S3 sidecar (lead-approved 2026-12-12; modelled on an earlier reviewed
# per-checkpoint sync). Why: `run` copied ~/oi/ckpt to S3 only after an attempt ended and at the end, so a
# host lost mid-attempt (spot loss, the auto-terminate timer, a hang) lost every checkpoint of that attempt; the compute
# rule wants checkpoints synced as they are written. A tmux session <TAG>-s3 next to the job runs ~/oi/bin/oi-ckpt-sync
# (below). Every OI_CKPT_SYNC_INT s (default 60) it finds the newest COMPLETE checkpoint (a checkpoint-*/ dir with
# trainer_state.json, as oi/train/sft.py writes under ~/oi/ckpt/<run_tag>/). Once that one has been the newest for one
# poll (seen as newest on two polls in a row, so HF has finished writing it), it is copied to
# s3://$BUCKET/$AGENT/$TAG/<run_tag>/<checkpoint>/ (the same place the attempt-end sync puts it: no new S3 layout) and
# checked with --dryrun. A checkpoint replaced by a newer one sooner than that is skipped (logged "not copied
# (superseded)"); with save_total_limit it may be rotated off disk before any sync. The attempt-end and final syncs still
# copy everything on disk at that time. A failure writes "!!! S3-SYNC-FAILED" into the job log and is retried on the
# next poll. It reads files only: it never signals, pauses or touches the job. It exits when the
# job log's ^DONE count GROWS past the count taken just before the job started (a reused TAG's old DONE
# must not stop it at once), and logs its start and exit reason to ~/oi/logs/<TAG>-s3.log. tmux checks use exact
# targets (-t =TAG) so TAG `foo` never matches `foo-s3`. The attempt-end and final syncs are unchanged.
CKPT_INT=${OI_CKPT_SYNC_INT:-60}
[[ "$CKPT_INT" =~ ^[0-9]+$ ]] || { echo "bad OI_CKPT_SYNC_INT: $CKPT_INT (seconds)"; exit 1; }
# install_ckpt_sync IP TAG [sidecar]: writes ~/oi/bin/oi-ckpt-sync on the host and prints the job log's current ^DONE
# count (the sidecar's exit base). With `sidecar` it first refuses (exit 4/5) unless tmux =TAG is up and =TAG-s3 is not.
install_ckpt_sync() {
  local pre=""
  [[ "${3:-}" == sidecar ]] && pre="tmux has-session -t =$2 2>/dev/null || { echo 'no tmux session $2 on this host (start the job with run)' >&2; exit 4; }; \
! tmux has-session -t =$2-s3 2>/dev/null || { echo 'tmux session $2-s3 is already running on this host: check its log (~/oi/logs/$2-s3.log); a leftover from an earlier run of this TAG also stops at this job'\''s DONE. To replace it: tmux kill-session -t =$2-s3, then sidecar again' >&2; exit 5; }; "
  ssh "${SSH_OPTS[@]}" "ubuntu@$1" "${pre}mkdir -p ~/oi/bin ~/oi/logs && t=~/oi/bin/.oi-ckpt-sync.\$\$ && cat > \$t && chmod 755 \$t && mv -f \$t ~/oi/bin/oi-ckpt-sync && { grep -c '^DONE' ~/oi/logs/$2.log 2>/dev/null || true; }" <<'OI_CKPT_SYNC_EOF'
#!/bin/bash
# oi-ckpt-sync TAG BUCKET AGENT [INT] [BASE] - written by code/ops/aws/oi-aws.sh (run / sidecar); runs in tmux TAG-s3.
# Copies the newest complete checkpoint under ~/oi/ckpt to s3://BUCKET/AGENT/TAG/<run>/<checkpoint>/ once it has been
# the newest for one poll, and verifies it; one replaced sooner is skipped (logged). A failure goes into ~/oi/logs/TAG.log as "!!! S3-SYNC-FAILED" and is retried next poll. Reads files only. Exits when
# the job log's ^DONE count grows past BASE (default: the count now). OI_CKPT_POLLS=N stops after N polls (tests only).
TAG=$1; BUCKET=$2; AGENT=$3; INT=${4:-60}; JOB=$HOME/oi/logs/$TAG.log; seen=""; last=""; n=0
dones() { local c; c=$(grep -c '^DONE' "$JOB" 2>/dev/null); echo "${c:-0}"; }
base=${5:-}; [[ "$base" =~ ^[0-9]+$ ]] || base=$(dones)
now() { date -u +%FT%TZ; }
echo "$(now) oi-ckpt-sync start tag=$TAG dest=s3://$BUCKET/$AGENT/$TAG/ int=${INT}s done_lines_at_start=$base"
fail() {
  echo "!!! S3-SYNC-FAILED (checkpoint $1, $(now)): checkpoint NOT on S3 ($2); retried next poll; see ~/oi/logs/$TAG-s3.log" >> "$JOB"
  echo "$(now) FAILED $1: $2"
}
while true; do
  cur=$(ls -t "$HOME"/oi/ckpt/*/checkpoint-*/trainer_state.json 2>/dev/null | head -n 1)
  if [ -n "$seen" ] && [ "$seen" != "$last" ] && [ "$cur" != "$seen" ]; then
    old=$(dirname "$seen"); echo "$(now) ${old#"$HOME"/oi/ckpt/} not copied (superseded before it was the newest for one poll; the attempt-end/final sync copies what is still on disk)"
  fi
  if [ -n "$cur" ] && [ "$cur" = "$seen" ] && [ "$cur" != "$last" ]; then
    dir=$(dirname "$cur"); rel=${dir#"$HOME"/oi/ckpt/}; dest="s3://$BUCKET/$AGENT/$TAG/$rel/"
    if [ -z "$BUCKET" ]; then
      fail "$rel" "no bucket configured"
    elif ! out=$(aws s3 sync "$dir" "$dest" --only-show-errors 2>&1); then
      fail "$rel" "aws s3 sync failed: $(echo "$out" | tail -n 1)"
    elif ! pend=$(aws s3 sync "$dir" "$dest" --dryrun 2>&1) || [ -n "$pend" ]; then
      fail "$rel" "not verified, still pending: $(echo "$pend" | tail -n 1)"
    else
      last=$cur; echo "$(now) $rel on S3 ($dest)"
    fi
  fi
  seen=$cur; n=$((n+1))
  d=$(dones); if [ "$d" -gt "$base" ]; then echo "$(now) oi-ckpt-sync exit: DONE lines $base -> $d"; exit 0; fi
  if [ -n "${OI_CKPT_POLLS:-}" ] && [ "$n" -ge "$OI_CKPT_POLLS" ]; then
    echo "$(now) oi-ckpt-sync exit: OI_CKPT_POLLS=$OI_CKPT_POLLS reached"; exit 0
  fi
  sleep "$INT"
done
OI_CKPT_SYNC_EOF
}
# start_ckpt_sync IP TAG BASE: start tmux TAG-s3 running the sidecar (BASE = the job log's ^DONE count before the job).
start_ckpt_sync() {
  on "$1" "tmux new-session -d -s $2-s3 \"~/oi/bin/oi-ckpt-sync $2 '$BUCKET' $AGENT $CKPT_INT $3 >> ~/oi/logs/$2-s3.log 2>&1\""
}

cmd=${1:-status}; shift || true
# OI_HOST only for run/tail/status (+ sidecar, sync, bootstrap), and the chosen instance must be a running one of THIS agent (the filter
# above already requires Project + Agent tags, so another agent's instance looks the same as a missing one).
if [[ -n "$ONE" ]]; then
  [[ "$cmd" =~ ^(run|tail|status|sidecar|sync|bootstrap)$ ]] || { echo "refusing: OI_HOST applies only to run, tail, status, sidecar, sync and bootstrap (unset it for $cmd)"; exit 1; }
  [[ -n "$(hosts)" ]] || { echo "refusing: OI_HOST=$ONE is not a running instance tagged Project=owned-intel, Agent=$AGENT"; exit 1; }
fi
case "$cmd" in
launch)
  TYPE=${1:-$TYPE_DEFAULT}
  # no instance profile = no S3 sync for the whole run (E17, train Phase 2). Refuse unless the operator
  # says so explicitly (OI_ALLOW_NO_S3=1, only with the project lead's explicit OK, rule since 2026-12-11), and then say it loudly.
  if [[ -z "$PROFILE_ARN_NAME" ]]; then
    no_s3_override launch "$TYPE" || { echo "refusing: no OI_INSTANCE_PROFILE, so the instance cannot save results to S3 (compute rule). Ask the project owner to create the instance profile in the AWS console, then set OI_INSTANCE_PROFILE. Override (only with the project lead's explicit OK, recorded in your run notes): OI_ALLOW_NO_S3=1 OI_ALLOW_NO_S3_WHY='<lead OK: when/where>', then keep watch-pull running"; exit 1; }
    echo "!!! OI_ALLOW_NO_S3=1: launching WITHOUT an instance role; the boot preflight will fail and every S3 sync will fail"
  fi
  if [[ ! -f "$PEM" && $DRY != 1 ]]; then
    a ec2 create-key-pair --key-name "$KEY" --key-type ed25519 --query KeyMaterial --output text > "$PEM"; chmod 600 "$PEM"
  fi
  if [[ $DRY == 1 ]]; then MYIP=203.0.113.1; else MYIP=$(my_ip) || exit 1; fi   # a bad checkip answer fails loudly
  SG=$(a ec2 describe-security-groups --filters Name=group-name,Values=$SG_NAME --query 'SecurityGroups[0].GroupId' --output text)
  if [[ "$SG" == "None" ]]; then
    SG=$(a ec2 create-security-group --group-name $SG_NAME --description "$SG_DESC" \
         --tag-specifications 'ResourceType=security-group,Tags=[{Key=Project,Value=owned-intel}]' --query GroupId --output text)
  fi
  a ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port 22 --cidr "$MYIP/32" >/dev/null 2>&1 || true
  # Deep Learning Base GPU AMI (Ubuntu 22.04) has NVIDIA driver + CUDA; looked up by name pattern at launch time.
  AMI=$(a ec2 describe-images --owners amazon \
        --filters "Name=name,Values=Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)*" Name=state,Values=available \
        --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
  # OI_SUBNET (optional, additive): pin an AZ/subnet when the default AZ has no capacity for the GPU type
  # OI_INSTANCE_PROFILE (optional, additive): instance role for S3 sync from the instance
  a ec2 run-instances --image-id "$AMI" --instance-type "$TYPE" --key-name "$KEY" --security-group-ids "$SG" ${OI_SUBNET:+--subnet-id "$OI_SUBNET"} \
    ${PROFILE_ARN_NAME:+--iam-instance-profile "Name=$PROFILE_ARN_NAME"} \
    --instance-initiated-shutdown-behavior terminate \
    --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=200,VolumeType=gp3,DeleteOnTermination=true}' \
    --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=oi-$AGENT},{Key=Project,Value=owned-intel},{Key=Agent,Value=$AGENT}]" \
                         "ResourceType=volume,Tags=[{Key=Project,Value=owned-intel},{Key=Agent,Value=$AGENT}]" \
    --user-data "$(user_data)" --query 'Instances[0].InstanceId' --output text
  echo "auto-terminate in ${MAX_HOURS}h (OI_MAX_HOURS); record instance id + time in your run notes"
  [[ -n "$PROFILE_ARN_NAME" ]] && echo "instance profile $PROFILE_ARN_NAME: S3 sync on every run attempt and at shutdown" \
    || echo "WARNING: no OI_INSTANCE_PROFILE -> no S3 sync from the instance; keep 'watch-pull' running and 'pull' before the timer"
  [[ $DRY == 1 ]] || { a ec2 wait instance-running --filters "${F[@]}" Name=instance-state-name,Values=pending,running; hosts; } ;;
status)
  # one "S3 <name> <iid>: <S3-STATUS>" line per host after the usual list; exit 1 if any host is not OK.
  H=$(hosts); [[ -n "$H" ]] && echo "$H"
  [[ $DRY == 1 ]] && { echo "dry: status also reads ~/oi/logs/S3-STATUS on every host"; exit 0; }
  rc=0
  while read -r name ip iid; do
    [[ -z "$iid" ]] && continue
    st=$(s3_state "$ip"); echo "S3 $name $iid: $st"
    [[ "$st" == OK* ]] || { echo "!!! S3 NOT OK on $iid: results are not being saved to S3"; rc=1; }
  done <<< "$H"
  exit $rc ;;
preflight)
  # (re)install the current host sync script + config and run the write/read check on every host now
  # (for hosts launched before the boot preflight existed, after `bootstrap` installed the aws CLI, or after the role was attached).
  # DRY prints only (before, the echoed aws line was read as a host and ssh went to "--profile").
  [[ $DRY == 1 ]] && { echo "dry: preflight would install /usr/local/bin/oi-s3-sync + /etc/oi/s3.env and run the S3 write/read check on each running host of Agent=$AGENT; nothing installed"; exit 0; }
  rc=0
  while read -r name ip iid; do
    echo "== $name $iid"
    ssh "${SSH_OPTS[@]}" "ubuntu@$ip" 'sudo tee /usr/local/bin/oi-s3-sync >/dev/null && sudo chmod 755 /usr/local/bin/oi-s3-sync' < "$HOST_SYNC"
    on "$ip" "sudo mkdir -p /etc/oi && printf 'OI_BUCKET=%s\\nOI_AGENT=%s\\n' '$BUCKET' '$AGENT' | sudo tee /etc/oi/s3.env >/dev/null; /usr/local/bin/oi-s3-sync preflight" || true   # report every host, then exit 1
    st=$(s3_state "$ip"); echo "S3 $name $iid: $st"
    [[ "$st" == OK* ]] || rc=1
  done < <(hosts)
  exit $rc ;;
allow-ip)
  MYIP=$(my_ip) || exit 1   # an empty or bad checkip answer used to add "/32" silently (|| true below)
  SG=$(a ec2 describe-security-groups --filters Name=group-name,Values=$SG_NAME --query 'SecurityGroups[0].GroupId' --output text)
  a ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port 22 --cidr "$MYIP/32" >/dev/null 2>&1 || true
  echo "SSH allowed from: $(a ec2 describe-security-groups --group-ids "$SG" --query 'SecurityGroups[0].IpPermissions[].IpRanges[].CidrIp' --output text)" ;;
ssh-rules)
  [[ $DRY == 1 ]] && { echo "dry: ssh-rules reads $SG_NAME's port-22 rules (read only)"; exit 0; }
  SG=$(project_sg) || exit 1; ME=$(my_ip) || exit 1; CIDRS=$(ssh_cidrs "$SG")
  echo "$SG_NAME ($SG): tcp 22 ingress"
  while IFS= read -r c; do
    [[ -z "$c" ]] && continue
    if [[ "$c" == "$ME/32" ]]; then echo "  $c  <- this laptop (current)"; else echo "  $c"; fi
  done <<< "$CIDRS"
  grep -qxF "$ME/32" <<< "$CIDRS" || echo "!!! this laptop's IP $ME/32 is NOT allowed: run allow-ip"
  # Rules that also open port 22 but are not tcp 22-22 (all traffic, a port range, IPv6): shown, never touched here.
  OTHER=$(a ec2 describe-security-groups --group-ids "$SG" --output text \
    --query 'SecurityGroups[0].IpPermissions[?!(IpProtocol==`tcp` && FromPort==`22` && ToPort==`22`)].[IpProtocol,FromPort,ToPort]' || true)
  [[ -z "$OTHER" ]] || echo "other ingress rules (not managed by revoke-stale-ip; review by hand):"$'\n'"$OTHER"
  ;;
revoke-stale-ip)
  # Removes only tcp 22-22 IPv4 /32 rules other than this laptop's current IP, in the project SG only. Refuses unless the
  # current IP is allowed, so the laptop (shared by every agent) keeps access. It always prints the plan
  # first and removes nothing without --yes; --keep IP (optional) must equal checkip's answer, so the operator states
  # which IP stays. Prints every rule it removes.
  YES=0; KEEP=""
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --yes) YES=1 ;;
      --keep) KEEP=${2:?--keep needs an IP}; shift ;;
      *) echo "usage: revoke-stale-ip [--keep IP] [--yes]"; exit 1 ;;
    esac; shift
  done
  [[ $DRY == 1 ]] && { echo "dry: revoke-stale-ip would remove $SG_NAME's port-22 /32 rules except the current IP"; exit 0; }
  SG=$(project_sg) || exit 1; ME=$(my_ip) || exit 1; CIDRS=$(ssh_cidrs "$SG")
  [[ -z "$KEEP" || "$KEEP" == "$ME" || "$KEEP" == "$ME/32" ]] || { echo "refusing: --keep $KEEP is not this laptop's current IP ($ME per checkip)"; exit 1; }
  grep -qxF "$ME/32" <<< "$CIDRS" || { echo "refusing: this laptop's IP $ME/32 is not in $SG_NAME ($SG); run allow-ip first so it keeps access"; exit 1; }
  GONE=(); HAND=()
  while IFS= read -r c; do
    [[ -z "$c" || "$c" == "$ME/32" ]] && continue
    if [[ "$c" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}/32$ ]]; then GONE+=("$c"); else HAND+=("$c"); fi
  done <<< "$CIDRS"
  echo "plan for $SG_NAME ($SG), tcp 22:"
  echo "  keep:   $ME/32 (this laptop, current)"
  for c in ${HAND[@]+"${HAND[@]}"}; do echo "  keep:   $c (not a single /32; review by hand)"; done
  for c in ${GONE[@]+"${GONE[@]}"}; do echo "  remove: $c"; done
  if [[ $YES != 1 ]]; then echo "plan only: nothing removed. Re-run with --yes to remove ${#GONE[@]} rule(s)."; exit 0; fi
  rc=0; removed=0
  for c in ${GONE[@]+"${GONE[@]}"}; do
    [[ "$c" == "$ME/32" ]] && continue   # never the current IP (already excluded above; kept as a last guard)
    if a ec2 revoke-security-group-ingress --group-id "$SG" --ip-permissions "IpProtocol=tcp,FromPort=22,ToPort=22,IpRanges=[{CidrIp=$c}]" >/dev/null; then
      echo "removed: $c"; removed=$((removed + 1))
    else echo "!!! could not remove $c"; rc=1; fi
  done
  echo "$SG_NAME ($SG): removed $removed stale /32 rule(s); kept $ME/32"
  exit $rc ;;
bootstrap)
  # (copy of sync's pattern): name the targets before touching any. Without OI_HOST that is every running
  # host of the agent, and apt + the uv installer re-run under any job there. Exit codes are unchanged (additive only).
  if [[ $DRY == 1 ]]; then
    echo "dry: bootstrap would run apt (tmux rsync awscli), the uv installer and uv python install 3.13 on ${ONE:+OI_HOST=$ONE only, }each running host of Agent=$AGENT$([[ -n "$ONE" ]] || echo " (EVERY one: set OI_HOST=<instance-id> to bootstrap one)"); nothing bootstrapped"
    exit 0
  fi
  H=$(hosts) || { echo "!!! could not list the running instances of Agent=$AGENT (aws describe-instances failed): nothing bootstrapped"; H=""; }
  echo "bootstrap targets for Agent=$AGENT${ONE:+ (OI_HOST=$ONE)}: $(grep -c . <<< "$H" || true) host(s)"
  [[ -n "$H" ]] && while read -r name ip iid; do echo "  $name $ip $iid"; done <<< "$H"
  [[ -z "$ONE" && $(grep -c . <<< "$H" || true) -gt 1 ]] && echo "note: no OI_HOST, so EVERY host above is bootstrapped again (apt + uv installer, ~/.local/bin/uv rewritten), including any with a running job"
  while read -r name ip iid; do
    [[ -n "$name" ]] || continue
    echo "== $name $ip"
    ssh "${SSH_OPTS[@]}" "ubuntu@$ip" 'bash -s' <<'EOS'   # no -n here: the script arrives on stdin
set -e
sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq tmux rsync awscli >/dev/null
curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
~/.local/bin/uv python install 3.13 >/dev/null   # vLLM >=0.34 (needed for Qwen3.5/Gemma 4) resolves only on Python 3.13 in our lock
mkdir -p ~/oi/logs
echo bootstrap-ok
EOS
  done <<< "$H" ;;
sync)
  # Code version for every manifest written on the instance. A dirty tree means the sha does not describe
  # the code that runs, so it is refused unless OI_ALLOW_DIRTY=1 (then stamped "<sha>-dirty": smoke runs only).
  SHA=$(git -C "$HERE" rev-parse HEAD 2>/dev/null || echo unknown)
  if [[ -n "$(git -C "$HERE" status --porcelain --untracked-files=no 2>/dev/null)" ]]; then
    [[ "${OI_ALLOW_DIRTY:-0}" == 1 ]] || { echo "refusing: $HERE has uncommitted changes (commit first, or OI_ALLOW_DIRTY=1 for a smoke run)"; exit 1; }
    SHA="$SHA-dirty"
  fi
  [[ $DRY == 1 ]] && echo "stamp .oi_git_sha=$SHA"
  # Never on a host: one private file (SYNC_NEVER below) never leaves our machine. Every sync, by every agent, leaves it
  # out (anchored rsync exclude) and stops with exit 1 before uv sync if it is on the host after the rsync. This default
  # cannot be switched off. OI_SYNC_EXCLUDE adds more plain relative paths, treated the same way. The stamped sha still
  # names the commit; the excluded paths are printed for the run notes.
  SYNC_NEVER="configs/private-never-synced.jsonl"
  SYNC_PATHS="$SYNC_NEVER ${OI_SYNC_EXCLUDE:-}"
  SYNC_EXCL=()
  for x in $SYNC_PATHS; do
    [[ "$x" =~ ^[A-Za-z0-9._/-]+$ && "$x" != /* && "$x" != *..* ]] || { echo "refusing: OI_SYNC_EXCLUDE path '$x' must be a plain relative path inside the code tree"; exit 1; }
    SYNC_EXCL+=(--exclude "/$x")
  done
  echo "sync excludes: $SYNC_NEVER (always)${OI_SYNC_EXCLUDE:+ + OI_SYNC_EXCLUDE: $OI_SYNC_EXCLUDE}"
  # name the targets before touching any. Without OI_HOST that is every running host of the agent, and the
  # code under a job running on any of them changes (2026-12-12 13:19). Exit codes are unchanged (additive only).
  if [[ $DRY == 1 ]]; then
    echo "dry: sync would exclude $SYNC_PATHS and refuse a host where any is present"
    echo "dry: sync would rsync $HERE (sha $SHA) to ${ONE:+OI_HOST=$ONE only, }each running host of Agent=$AGENT$([[ -n "$ONE" ]] || echo " (EVERY one: set OI_HOST=<instance-id> to sync one)"); nothing synced"
    exit 0
  fi
  H=$(hosts) || { echo "!!! could not list the running instances of Agent=$AGENT (aws describe-instances failed): nothing synced"; H=""; }
  echo "sync targets for Agent=$AGENT${ONE:+ (OI_HOST=$ONE)}: $(grep -c . <<< "$H" || true) host(s)"
  [[ -n "$H" ]] && while read -r name ip iid; do echo "  $name $ip $iid"; done <<< "$H"
  [[ -z "$ONE" && $(grep -c . <<< "$H" || true) -gt 1 ]] && echo "note: no OI_HOST, so EVERY host above gets the new code, including any with a running job"
  while read -r name ip iid; do
    [[ -n "$name" ]] || continue
    echo "== $name $ip"
    on "$ip" 'mkdir -p ~/oi/code ~/oi/data/cord'
    # runs/aws/ is where `pull` puts host outputs, test-pass predictions included: never send it back out (
    # the host-side loop runner already excludes it).
    rsync -az --delete -e "ssh ${SSH_OPTS[*]}" --exclude .venv --exclude __pycache__ --exclude runs/outputs --exclude runs/aws \
      "${SYNC_EXCL[@]}" "$HERE/" "ubuntu@$ip:oi/code/"
    for x in $SYNC_PATHS; do  # an excluded path is never deleted by --delete, so a host that had it keeps it: refuse
      on "$ip" "test ! -e ~/oi/code/$x" \
        || { echo "!!! refusing: $x (excluded from sync) is present on $name ($iid); remove it there first. Sync stopped before uv sync"; exit 1; }
      echo "absent on $name: ~/oi/code/$x"
    done
    PROJ=$(cd "$HERE" && while [[ ! -f CLAUDE.md && $PWD != / ]]; do cd ..; done; pwd)
    # Only the slim (ground_truth-only) copy is synced: the full parquet is 2 GB of images the task never reads.
    # Test-split hygiene: slim/ also holds the CORD test parquet, so the copy is an
    # ALLOWLIST of train-* and validation-* files. --delete-excluded removes a test file an older sync left on the host.
    [[ -d "$PROJ/data/cord/slim" ]] && rsync -az --delete --delete-excluded -e "ssh ${SSH_OPTS[*]}" \
      --include 'train-*' --include 'validation-*' --exclude '*' "$PROJ/data/cord/slim/" "ubuntu@$ip:oi/data/cord/slim/"
    on "$ip" "echo $SHA > ~/oi/code/.oi_git_sha"
    on "$ip" "cd oi/code && ~/.local/bin/uv sync --python ${OI_PY:-3.13} --extra dev ${OI_EXTRAS:-} && echo sync-ok sha=$SHA"
  done <<< "$H" ;;
run)
  # `run --test RUN_TAG TAG CMD` = a test-split job: exactly one host, ONE attempt via
  # ops/run_once.sh (host sentinel ~/oi/test_once/RUN_TAG, always exits 0, so nothing retries), plus a laptop sentinel
  # ~/.oi/test_once/<agent>/RUN_TAG shared by every checkout (see seen_once) so the same test cannot be launched on a
  # second host. Plain `run` (training/dev, resumable
  # 5-try loop) is unchanged, except that it refuses a CMD that looks like a test pass or holds a laptop path.
  TEST_TAG=""
  # a job starts only on a host whose last S3 check (boot preflight / last sync) is OK. A mid-run sync
  # failure never stops a running job (that would waste the GPU time and risk the results); it is made loud instead:
  # a "!!! S3-SYNC-FAILED" line in the job log, FAILED in S3-STATUS, `status` exits 1, `watch-pull` prints a banner.
  s3_gate() {
    local st; st=$(s3_state "$1")
    [[ "$st" == OK* ]] && return 0
    if no_s3_override "run $TAG" "$2"; then
      echo "!!! OI_ALLOW_NO_S3=1: starting on $2 although S3 is not OK ($st); keep watch-pull running"
      # the same audit line goes into the host job log, next to the results it concerns
      on "$1" "mkdir -p ~/oi/logs; echo $(printf %q "!!! $(date -u +%FT%TZ) OI_ALLOW_NO_S3=1: started although S3 is not OK ($st); why: $OI_ALLOW_NO_S3_WHY") >> ~/oi/logs/$TAG.log"
      return 0
    fi
    echo "refusing: S3 is not OK on $2 ($st). Fix the role/CLI and run 'oi-aws.sh --agent $AGENT preflight', or OI_ALLOW_NO_S3=1 OI_ALLOW_NO_S3_WHY='<lead OK: when/where>' only with the lead's explicit OK"; return 1
  }
  if [[ "${1:-}" == "--test" ]]; then TEST_TAG=${2:?--test needs the test-guard RUN_TAG}; shift 2; fi
  TAG=${1:?TAG}; shift; CMDLINE="$*"; [[ -n "$CMDLINE" ]] || { echo "usage: run [--test RUN_TAG] TAG CMD..."; exit 1; }
  # A laptop path can never be right on the host (home is /home/ubuntu); an unquoted ~ is expanded HERE, not there
  # (A-v1-d's second false start). Quote it ('~/oi/...') or write \$HOME/oi/...
  if [[ "$CMDLINE" == *"$HOME"* || "$CMDLINE" =~ (^|[[:space:]=\'\"])/Users/ ]]; then
    echo "refusing: CMD holds a laptop path ($HOME or /Users/...): quote ~ ('~/oi/...') or use a host path like /home/ubuntu/oi/..."; exit 1
  fi
  if [[ -z "$TEST_TAG" ]] && [[ "$CMDLINE" =~ --split[=[:space:]]+test([^a-z0-9_-]|$)|--test-guard-tag|OI_TEST_APPROVED|eval_test|run_once ]]; then
    echo "refusing: this looks like a test-split job; use: oi-aws.sh --agent $AGENT run --test <run_tag> $TAG CMD... (single attempt)"; exit 1
  fi
  if [[ $DRY == 1 ]]; then   # print what would start; no ssh, no sentinel
    if [[ -n "$TEST_TAG" ]]; then echo "dry: run --test $TEST_TAG would start tmux $TAG (single attempt via ops/run_once.sh; no checkpoint sidecar) on the one host of Agent=$AGENT: $CMDLINE"
    else echo "dry: run would start, on each running host of Agent=$AGENT${ONE:+ (OI_HOST=$ONE)}, tmux $TAG (5-try resumable loop): $CMDLINE"
         echo "dry: + tmux $TAG-s3: ~/oi/bin/oi-ckpt-sync $TAG '$BUCKET' $AGENT $CKPT_INT <DONE count> (newest complete checkpoint to s3://$BUCKET/$AGENT/$TAG/ once newest for one poll; log ~/oi/logs/$TAG-s3.log)"; fi
    exit 0
  fi
  if [[ -n "$TEST_TAG" ]]; then
    # OI_HOST narrows hosts(), so the one-host count below would pass on a multi-host fleet.
    [[ -z "$ONE" ]] || { echo "refusing: OI_HOST cannot pick the host of a --test pass (the one-host rule counts the whole fleet for Agent=$AGENT; unset OI_HOST)"; exit 1; }
    [[ "$TEST_TAG" =~ ^[a-z0-9][a-z0-9-]*$ ]] || { echo "bad test run_tag: $TEST_TAG"; exit 1; }
    [[ -f "$HERE/runs/test_guard/$TEST_TAG.json" ]] || { echo "refusing: no test-guard receipt runs/test_guard/$TEST_TAG.json in $HERE (ops/test_guard.py first)"; exit 1; }
    H=$(hosts) || { echo "!!! could not list the running instances of Agent=$AGENT (aws describe-instances failed): test job $TEST_TAG NOT started; run exits 1"; exit 1; }
    n=$(grep -c . <<< "$H" || true)
    [[ "$n" == 1 ]] || { echo "refusing: --test needs exactly ONE running instance for Agent=$AGENT (found $n)"; exit 1; }
    mkdir -p "$ONCE_DIR"
    SEEN=$(seen_once "$TEST_TAG"); RELAUNCHED=0
    # not_started REASON: a start refused after the laptop sentinel was taken. A fresh sentinel is removed (nothing used
    # up). A relaunch sentinel is never removed; its relaunch.log gets a REFUSED line, so the log does not
    # read as if the relaunch had started.
    not_started() {
      if [[ $RELAUNCHED == 1 ]]; then echo "$(date +%FT%T%z) REFUSED before start (nothing started): $1" >> "$ONCE_DIR/$TEST_TAG/relaunch.log"
      else rmdir "$ONCE_DIR/$TEST_TAG" 2>/dev/null; fi
      exit 1
    }
    # A fresh launch needs NO sentinel anywhere AND wins the atomic mkdir (two launches racing: one loses here).
    if [[ -n "$SEEN" ]] || ! mkdir "$ONCE_DIR/$TEST_TAG" 2>/dev/null; then
      SEEN=$(seen_once "$TEST_TAG")
      if [[ -z "${OI_TEST_RELAUNCH:-}" ]]; then
        echo "refusing: test $TEST_TAG was already launched. A test split runs once per model: a relaunch needs OI_TEST_RELAUNCH='<why>' (logged), only with written approval and only if nothing was scored; otherwise only the project lead can allow it. Never delete a sentinel or change HOME to get past this. Sentinels:"
        while IFS= read -r f; do echo "  $f: $(cat "$f/launched" 2>/dev/null | tail -1)"; done <<< "$SEEN"
        exit 1
      fi
      mkdir -p "$ONCE_DIR/$TEST_TAG"
      echo "$(date +%FT%T%z) RELAUNCH from $HERE: $OI_TEST_RELAUNCH (earlier sentinels: ${SEEN//$'\n'/ })" >> "$ONCE_DIR/$TEST_TAG/relaunch.log"
      RELAUNCHED=1
    fi
    read -r name ip iid <<< "$H"
    # the receipt check above reads only the laptop copy. E22-T attempt 1 started on a
    # host whose code was synced before ops/test_guard.py wrote the receipt; the job failed safely at guard_receipt (no
    # test document read). Now the HOST's ~/oi/code/runs/test_guard/RUN_TAG.json (the file guard_receipt reads) must
    # exist with the laptop copy's sha256 before tmux starts. Missing, different or unreadable (ssh error) = refused, and
    # a refused start uses nothing up (the fresh laptop sentinel is removed, as for s3_gate). Checked before s3_gate, so
    # an OI_ALLOW_NO_S3 audit line is never written for a job that then does not start.
    WANT=$(local_sum "$HERE/runs/test_guard/$TEST_TAG.json")
    GOT=$(on "$ip" "sha256sum ~/oi/code/runs/test_guard/$TEST_TAG.json 2>/dev/null | cut -d' ' -f1") || GOT=""
    if [[ ! "$WANT" =~ ^[0-9a-f]{64}$ || "$GOT" != "$WANT" ]]; then
      # ${GOT:-x} expands to $GOT when GOT is set, so 0416285 printed the host sha twice
      if [[ -n "$GOT" ]]; then WHY="different from the laptop copy (host sha256 $GOT, laptop $WANT)"; else WHY="missing or unreadable"; fi
      echo "refusing: the test-guard receipt on $name ($iid), ~/oi/code/runs/test_guard/$TEST_TAG.json, is $WHY. Run 'OI_HOST=$iid oi-aws.sh --agent $AGENT sync' after ops/test_guard.py, then retry. Test job $TEST_TAG NOT started; nothing used up"
      not_started "test-guard receipt on $name ($iid) $WHY"
    fi
    s3_gate "$ip" "$iid" || not_started "S3 not OK on $name ($iid)"   # a refused start uses nothing up
    # CMD goes to run_once.sh as ONE %q-quoted word (eval'd there), so `a && b` or `X=1 cmd` stay inside the single attempt
    echo "$(date +%FT%T%z) $name $iid tmux=$TAG from=$HERE cmd: $CMDLINE" >> "$ONCE_DIR/$TEST_TAG/launched"
    on "$ip" "mkdir -p ~/oi/logs; tmux new-session -d -s $TAG 'cd ~/oi/code && export OI_DATA_DIR=\$HOME/oi/data OI_AGENT=$AGENT OI_GIT_SHA=\$(cat ~/oi/code/.oi_git_sha 2>/dev/null); \
bash ~/oi/code/ops/run_once.sh $TEST_TAG $(printf %q "$CMDLINE") >> ~/oi/logs/$TAG.log 2>&1; \
/usr/local/bin/oi-s3-sync done-$TAG || echo \"!!! S3-SYNC-FAILED at the end: results NOT on S3 (cat ~/oi/logs/S3-STATUS)\" >> ~/oi/logs/$TAG.log; echo DONE >> ~/oi/logs/$TAG.log; tail -1 ~/oi/logs/s3sync.log >> ~/oi/logs/$TAG.log'" \
      || { echo "!!! test job $TEST_TAG did NOT start (tmux $TAG on $name, $iid): run exits 1. If ssh dropped after tmux started, it may be running anyway. The laptop sentinel $ONCE_DIR/$TEST_TAG stays, so a plain retry is refused: check the host first (oi-aws.sh --agent $AGENT tail $TAG; ~/oi/test_once/$TEST_TAG there), then see the failed-start notes in this script's header"; exit 1; }
    echo "started test job $TEST_TAG (single attempt) in tmux $TAG on $name; watch: oi-aws.sh --agent $AGENT tail $TAG"
    exit 0
  fi
  # An empty or failed host list is a failed start, not a silent exit 0; rc starts at 0
  # so an exported rc never leaks in.
  rc=0
  H=$(hosts) || { echo "!!! could not list the running instances of Agent=$AGENT (aws describe-instances failed): job $TAG NOT started; run exits 1"; exit 1; }
  [[ -n "$H" ]] || { echo "!!! no running instance for Agent=$AGENT${ONE:+ with OI_HOST=$ONE}: job $TAG NOT started; run exits 1"; exit 1; }
  while read -r name ip iid; do
    s3_gate "$ip" "$iid" || { rc=1; continue; }
    # install the checkpoint sidecar first and take the job log's ^DONE count BEFORE the job starts, so the
    # sidecar stops on this job's DONE only. If the install fails the job is not started on this host (nothing lost).
    B=$(install_ckpt_sync "$ip" "$TAG") || { echo "!!! could not install the checkpoint sidecar on $name ($iid): job $TAG NOT started there"; rc=1; continue; }
    B=$(tail -n 1 <<< "$B"); [[ "$B" =~ ^[0-9]+$ ]] || B=0
    # Loop wrapper: re-runs CMD (which must resume from its latest checkpoint) until it exits 0, up to 5 tries,
    # syncing ~/oi/ckpt to S3 after every attempt. tmux keeps it alive after SSH drops; log is tail-able.
    on "$ip" "tmux new-session -d -s $TAG 'cd ~/oi/code && export OI_DATA_DIR=\$HOME/oi/data OI_AGENT=$AGENT OI_RESUME=1 OI_GIT_SHA=\$(cat ~/oi/code/.oi_git_sha 2>/dev/null); \
for i in 1 2 3 4 5; do ( $CMDLINE ) >> ~/oi/logs/$TAG.log 2>&1 && break; echo \"attempt \$i failed, resuming\" >> ~/oi/logs/$TAG.log; \
[ -n \"$BUCKET\" ] && aws s3 sync ~/oi/ckpt s3://$BUCKET/$AGENT/$TAG/ --only-show-errors; /usr/local/bin/oi-s3-sync attempt-$TAG || echo \"!!! S3-SYNC-FAILED after attempt \$i: results NOT on S3 (cat ~/oi/logs/S3-STATUS)\" >> ~/oi/logs/$TAG.log; sleep 10; done; \
[ -n \"$BUCKET\" ] && aws s3 sync ~/oi/ckpt s3://$BUCKET/$AGENT/$TAG/ --only-show-errors; /usr/local/bin/oi-s3-sync done-$TAG || echo \"!!! S3-SYNC-FAILED at the end: results NOT on S3 (cat ~/oi/logs/S3-STATUS)\" >> ~/oi/logs/$TAG.log; echo DONE >> ~/oi/logs/$TAG.log; tail -1 ~/oi/logs/s3sync.log >> ~/oi/logs/$TAG.log'" \
      || { echo "!!! job $TAG did NOT start on $name ($iid): no sidecar started there (if ssh dropped after tmux started, it may be running anyway: OI_HOST=$iid oi-aws.sh --agent $AGENT tail $TAG)"; rc=1; continue; }   # exit 1
    echo "started tmux session $TAG on $name; watch: oi-aws.sh --agent $AGENT tail $TAG"
    if start_ckpt_sync "$ip" "$TAG" "$B"; then
      echo "started tmux session $TAG-s3 on $name (newest complete checkpoint to s3://$BUCKET/$AGENT/$TAG/ once newest for one poll); watch: oi-aws.sh --agent $AGENT tail $TAG-s3"
    else
      echo "!!! checkpoint sidecar $TAG-s3 NOT started on $name ($iid); the job runs, but checkpoints reach S3 only at attempt end. Start it: OI_HOST=$iid oi-aws.sh --agent $AGENT sidecar $TAG (if that says $TAG-s3 is already running, a leftover from an earlier run of $TAG is there: it also stops at this job's DONE; see its log)"; rc=1
    fi
  done <<< "$H"
  exit "$rc" ;;
sidecar)
  # start ONLY the checkpoint sidecar for a job `run` already started (e.g. its sidecar step failed). Per host
  # it refuses unless tmux =TAG is up and =TAG-s3 is not (exact targets), so it never doubles a sidecar or invents a job.
  # It never touches the job. Its exit base is the job log's ^DONE count now (the job is still running).
  TAG=${1:?usage: sidecar TAG}
  if [[ $DRY == 1 ]]; then echo "dry: sidecar would start tmux $TAG-s3 (~/oi/bin/oi-ckpt-sync $TAG '$BUCKET' $AGENT $CKPT_INT <DONE count>, log ~/oi/logs/$TAG-s3.log) on each running host of Agent=$AGENT${ONE:+ (OI_HOST=$ONE)} where tmux $TAG is up"; exit 0; fi
  rc=0; H=$(hosts); [[ -n "$H" ]] || { echo "refusing: no running instance for Agent=$AGENT${ONE:+ with OI_HOST=$ONE}"; exit 1; }
  while read -r name ip iid; do
    B=$(install_ckpt_sync "$ip" "$TAG" sidecar) || { echo "!!! sidecar NOT started on $name ($iid)"; rc=1; continue; }
    B=$(tail -n 1 <<< "$B"); [[ "$B" =~ ^[0-9]+$ ]] || B=0
    if start_ckpt_sync "$ip" "$TAG" "$B"; then echo "started tmux session $TAG-s3 on $name; watch: oi-aws.sh --agent $AGENT tail $TAG-s3"
    else echo "!!! sidecar NOT started on $name ($iid)"; rc=1; fi
  done <<< "$H"
  exit "$rc" ;;
tail)
  TAG=${1:?TAG}
  [[ $DRY == 1 ]] && { echo "dry: tail would follow ~/oi/logs/$TAG.log (ssh -t, tail -n 40 -f) on each running host of Agent=$AGENT${ONE:+ (OI_HOST=$ONE)}; nothing opened"; exit 0; }   # DRY prints only
  while read -r name ip iid; do echo "== $name"; ssh -t "${SSH_OPTS[@]}" "ubuntu@$ip" "tail -n 40 -f ~/oi/logs/$TAG.log"; done < <(hosts) ;;
pull)
  [[ $DRY == 1 ]] && { echo "dry: pull would copy runs/ from each running host of Agent=$AGENT into $HERE/runs/ and verify sha256 of every file; nothing pulled"; exit 0; }   # DRY prints only
  rc=0
  while read -r name ip iid; do pull_one "$name" "$ip" "$iid" || rc=1; done < <(hosts)
  exit $rc ;;
watch-pull)
  # Laptop safety net (generalises an earlier per-run pull loop): pull + verify every INT s while any instance runs.
  INT=${1:-300}
  [[ $DRY == 1 ]] && { echo "dry: watch-pull would pull + verify every $INT s from each running host of Agent=$AGENT until none is left; nothing pulled"; exit 0; }   # DRY prints only
  while :; do
    H=$(hosts); [[ -z "$H" ]] && { echo "$(date +%FT%T) no instances left for Agent=$AGENT; stopping"; break; }
    while read -r name ip iid; do
      pull_one "$name" "$ip" "$iid" || true
      st=$(s3_state "$ip"); [[ "$st" == OK* ]] || echo "!!! $(date +%FT%T) S3 NOT OK on $iid ($name): $st -- this pull is the ONLY copy"
    done <<< "$H"
    [[ $DRY == 1 ]] && break; sleep "$INT"
  done ;;
s3sync)
  [[ -n "$BUCKET" ]] || { echo "OI_BUCKET not set"; exit 1; }
  [[ $DRY == 1 ]] && { echo "dry: s3sync would copy ~/oi/ckpt to s3://$BUCKET/$AGENT/ and run oi-s3-sync manual on each running host of Agent=$AGENT; nothing synced"; exit 0; }   # DRY prints only
  # A failed or skipped ckpt copy must not end the command under set -e before the host check runs (a host that was
  # never bootstrapped has no ~/oi/ckpt; found in the 2026-12-11 A4 check). The host check's own exit code is kept
  # (before, `; tail` hid it) and the command exits 1 if any host failed.
  rc=0
  while read -r name ip iid; do
    on "$ip" "if [ -d ~/oi/ckpt ]; then aws s3 sync ~/oi/ckpt s3://$BUCKET/$AGENT/ --only-show-errors && echo 'ckpt synced'; else echo 'no ~/oi/ckpt (not bootstrapped): ckpt copy skipped'; fi" || { echo "!!! ckpt copy to s3://$BUCKET/$AGENT/ FAILED on $iid"; rc=1; }
    on "$ip" "/usr/local/bin/oi-s3-sync manual; r=\$?; tail -1 ~/oi/logs/s3sync.log 2>/dev/null; exit \$r" || { echo "!!! S3 sync FAILED on $iid"; rc=1; }
  done < <(hosts)
  exit $rc ;;
teardown)
  # Refuse any instance whose results are not pulled + verified. Running instances are checked against
  # their verified-pull marker; stopped ones cannot be checked. OI_FORCE_TEARDOWN=1 overrides; the override is logged.
  if [[ $DRY != 1 ]]; then
    refuse=0
    while read -r iid state ip; do
      [[ -z "$iid" ]] && continue
      if [[ "$state" == running && "$ip" != None ]] && pulled_ok "$iid" "$ip"; then echo "ok: $iid results pulled + verified"
      elif [[ "$state" == pending ]]; then echo "ok: $iid pending (no results yet)"
      else echo "REFUSE: $iid ($state) has no verified pull covering its newest result (run: oi-aws.sh --agent $AGENT pull)"; refuse=1; fi
    done < <(a ec2 describe-instances --filters "${F[@]}" Name=instance-state-name,Values=pending,running,stopped \
               --query 'Reservations[].Instances[].[InstanceId,State.Name,PublicIpAddress]' --output text)
    if [[ $refuse == 1 ]]; then
      [[ "${OI_FORCE_TEARDOWN:-0}" == 1 ]] || { echo "teardown refused; OI_FORCE_TEARDOWN=1 to override (record why in your run notes)"; exit 1; }
      mkdir -p "$PULLED"; echo "$(date +%FT%T) FORCED teardown by Agent=$AGENT" >> "$PULLED/forced.log"
    fi
  else echo "dry: teardown checks verified pulls first"; fi
  IDS=$(a ec2 describe-instances --filters "${F[@]}" Name=instance-state-name,Values=pending,running,stopped \
        --query 'Reservations[].Instances[].InstanceId' --output text)
  [[ -n "$IDS" ]] && a ec2 terminate-instances --instance-ids $IDS --query 'TerminatingInstances[].InstanceId' --output text || echo "nothing to terminate for Agent=$AGENT" ;;
*) sed -n 2,76p "$0"; exit 1 ;;
esac
