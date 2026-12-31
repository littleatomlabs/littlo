"""DRY_RUN=1 never reaches a host: every subcommand prints only (2026-12-12).

Why: under DRY_RUN=1 `a` echoes the aws command instead of running it, so hosts() returned that echoed line and
tail, pull, watch-pull, preflight and s3sync read it as a host and made REAL ssh/rsync attempts to "--profile" (the
same bug fixed for sync and bootstrap). Header line 30 promises that DRY prints only. These tests run every
subcommand under DRY_RUN=1 with stub ssh/rsync/curl/aws on PATH that only log, and prove:
  1. tail, pull, watch-pull, preflight and s3sync each print their own "dry: …" summary, exit 0, and make no
     ssh/rsync call (and the summary names the agent and, for tail, OI_HOST when given);
  2. no subcommand at all makes an ssh or rsync call under DRY (the header line 30 claim);
  3. s3sync still refuses without a bucket first, as before.
The real (non-DRY) paths are unchanged: a stub comparison against main, when the DRY gates were added, found
(exit codes, stdout and every aws/ssh/rsync call with its stdin hash byte-identical); the S3 fail-loud,
pull-guard and host tests keep covering them.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LOGGER = '#!/bin/bash\necho "{name} $*" >> "$LOG"\nexit 0\n'
A1 = "i-0aaa00000000000a1"


@pytest.fixture
def dry(tmp_path):
    code = tmp_path / "code"
    (code / "ops/aws/host").mkdir(parents=True)
    shutil.copy(ROOT / "ops/aws/oi-aws.sh", code / "ops/aws/oi-aws.sh")
    shutil.copy(ROOT / "ops/aws/host/oi-s3-sync.sh", code / "ops/aws/host/oi-s3-sync.sh")
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    for name in ("ssh", "rsync", "curl", "aws", "scp"):
        (bin_ / name).write_text(LOGGER.format(name=name))
        (bin_ / name).chmod(0o755)
    log = tmp_path / "calls.log"
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "HOME": str(tmp_path), "DRY_RUN": "1",
           "LOG": str(log), "OI_BUCKET": "test-bucket", "OI_INSTANCE_PROFILE": "p"}  # fmt: skip
    for k in ("OI_HOST", "OI_ALLOW_NO_S3", "OI_ALLOW_NO_S3_WHY", "OI_TEST_RELAUNCH"):
        env.pop(k, None)

    def run(*args, **extra):
        if log.exists():
            log.unlink()
        r = subprocess.run([str(code / "ops/aws/oi-aws.sh"), "--agent", "infra", *args],
                           capture_output=True, text=True, env={**env, **extra}, timeout=20)  # fmt: skip
        r.host_calls = [
            ln
            for ln in (log.read_text().splitlines() if log.exists() else [])
            if ln.split()[0] in ("ssh", "rsync", "scp")
        ]
        return r

    return run


@pytest.mark.parametrize(
    "args, said",
    [
        (["tail", "e21-x"], "dry: tail would follow ~/oi/logs/e21-x.log (ssh -t, tail -n 40 -f) on each running host of Agent=infra; nothing opened"),
        (["pull"], "dry: pull would copy runs/ from each running host of Agent=infra into "),
        (["watch-pull", "5"], "dry: watch-pull would pull + verify every 5 s from each running host of Agent=infra until none is left; nothing pulled"),
        (["preflight"], "dry: preflight would install /usr/local/bin/oi-s3-sync + /etc/oi/s3.env and run the S3 write/read check on each running host of Agent=infra; nothing installed"),
        (["s3sync"], "dry: s3sync would copy ~/oi/ckpt to s3://test-bucket/infra/ and run oi-s3-sync manual on each running host of Agent=infra; nothing synced"),
    ],
)  # fmt: skip
def test_the_four_plus_watch_pull_print_only_under_dry(dry, args, said):
    r = dry(*args)
    assert r.returncode == 0, r.stdout + r.stderr
    assert said in r.stdout and r.host_calls == [], (
        r.stdout,
        r.host_calls,
    )  # before: ssh/rsync to "--profile"
    assert "--profile" not in r.stdout  # the echoed aws line is never read as a host


def test_tail_dry_names_oi_host(dry):
    r = dry("tail", "e21-x", OI_HOST=A1)
    assert (
        r.returncode == 0 and f"Agent=infra (OI_HOST={A1}); nothing opened" in r.stdout and r.host_calls == []
    )


def test_s3sync_still_refuses_without_a_bucket_first(dry):
    r = dry("s3sync", OI_BUCKET="")
    assert r.returncode == 1 and "OI_BUCKET not set" in r.stdout and r.host_calls == []


@pytest.mark.parametrize(
    "args",
    [["status"], ["tail", "x"], ["pull"], ["watch-pull", "1"], ["preflight"], ["s3sync"], ["sync"], ["bootstrap"],
     ["run", "x", "python", "-m", "y"], ["sidecar", "x"], ["teardown"], ["ssh-rules"], ["launch"]],
)  # fmt: skip
def test_no_subcommand_reaches_a_host_under_dry(dry, args):
    """Header line 30: under DRY_RUN=1 every host-touching subcommand prints a summary only."""
    r = dry(*args, OI_ALLOW_DIRTY="1")
    assert r.host_calls == [], (args, r.host_calls, r.stdout + r.stderr)
