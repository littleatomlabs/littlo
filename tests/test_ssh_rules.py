"""oi-aws.sh ssh-rules / revoke-stale-ip: stale laptop IPs are shown and removed from the project SG only.

Why: `allow-ip` only ever adds, so each old laptop IP stayed open on port 22 in the shared SG (owned-intel-ssh). A stale
IP can later belong to someone else. These tests use a stub `aws` that keeps security groups in files (nothing touches
AWS) and a stub `curl` for the laptop's public IP. They prove:
  1. ssh-rules lists the port-22 CIDRs, marks the current IP, warns if it is missing, and changes nothing;
  2. revoke-stale-ip removes every other port-22 /32, prints each one, and keeps the current IP;
  3. it refuses (and removes nothing) when the current IP is not allowed, when the IP cannot be read, when the SG is
     ambiguous (0 or 2 groups by name), when the group isn't launch's (description), or is tagged for another project;
  4. it only ever names the project SG in a revoke call, never removes a non-/32 rule, and refuses OI_HOST;
  5. it prints its plan and removes nothing without --yes; --keep must equal checkip's answer (S1); a
     group with any tags needs Project=owned-intel, no description fallback (N1); allow-ip fails loudly on a bad
     checkip answer instead of adding "/32" (N3).
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SG, OTHER_SG = "sg-0123456789abcdef0", "sg-0aaaaaaaaaaaaaaaa"
ME = "198.51.100.7"
STALE = ["203.0.113.10/32", "203.0.113.11/32", "192.0.2.44/32"]

# $SGS_FILE rows: "<id>\t<description>\t<Project tag or None>\t<number of tags>" for every group named owned-intel-ssh.
# $RULES_DIR/<sg-id>: one tcp 22-22 CIDR per line. $OTHER_RULES: text for the non-tcp-22 query.
AWS_STUB = r"""#!/bin/bash
printf '%s\n' "$*" >> "$AWS_LOG"
case "$*" in
  *describe-security-groups*--filters*) cat "$SGS_FILE" ;;
  *describe-security-groups*--group-ids*"?!("*) cat "${OTHER_RULES:-/dev/null}" ;;
  *describe-security-groups*--group-ids*)
    for x in "$@"; do [[ "$x" == sg-* ]] && sg=$x; done
    paste -sd '\t' "$RULES_DIR/$sg" ;;
  *authorize-security-group-ingress*) ;;
  *revoke-security-group-ingress*)
    for x in "$@"; do [[ "$x" == sg-* ]] && sg=$x; [[ "$x" == *CidrIp=* ]] && c=${x#*CidrIp=} && c=${c%\}]}; done
    [[ "${FAKE_REVOKE_FAIL:-}" == "$c" ]] && exit 254
    grep -vxF "$c" "$RULES_DIR/$sg" > "$RULES_DIR/$sg.tmp"; mv "$RULES_DIR/$sg.tmp" "$RULES_DIR/$sg" ;;
esac
exit 0
"""
CURL_STUB = """#!/bin/bash
printf '%s\\n' "$FAKE_IP"
"""


@pytest.fixture
def sg(tmp_path):
    code = tmp_path / "code"
    (code / "ops/aws/host").mkdir(parents=True)
    shutil.copy(ROOT / "ops/aws/oi-aws.sh", code / "ops/aws/oi-aws.sh")
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    for name, body in (("aws", AWS_STUB), ("curl", CURL_STUB)):
        (bin_ / name).write_text(body)
        (bin_ / name).chmod(0o755)
    rules = tmp_path / "rules"
    rules.mkdir()
    (rules / SG).write_text("\n".join([STALE[0], f"{ME}/32", *STALE[1:]]) + "\n")
    (rules / OTHER_SG).write_text("203.0.113.10/32\n")  # another group with a stale-looking IP: must stay
    sgs = tmp_path / "sgs.txt"
    sgs.write_text(f"{SG}\tOwned Intelligence SSH only\towned-intel\t1\n")
    aws_log = tmp_path / "aws.log"
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "HOME": str(tmp_path), "DRY_RUN": "0",
           "AWS_LOG": str(aws_log), "SGS_FILE": str(sgs), "RULES_DIR": str(rules), "FAKE_IP": ME}  # fmt: skip
    env.pop("OI_HOST", None)

    def run(*args, **extra):
        return subprocess.run(
            [str(code / "ops/aws/oi-aws.sh"), "--agent", "infra", *args],
            capture_output=True, text=True, env={**env, **extra}, timeout=30,
        )  # fmt: skip

    run.rules = lambda g=SG: (rules / g).read_text().split()
    run.sgs, run.aws_log, run.tmp = sgs, aws_log, tmp_path
    return run


def _revokes(sg):
    return (
        [c for c in sg.aws_log.read_text().splitlines() if "revoke-security-group-ingress" in c]
        if sg.aws_log.exists()
        else []
    )


def test_ssh_rules_lists_and_marks_current_and_changes_nothing(sg):
    before = sg.rules()
    r = sg("ssh-rules")
    assert r.returncode == 0, r.stdout + r.stderr
    assert f"{ME}/32  <- this laptop (current)" in r.stdout and all(c in r.stdout for c in STALE)
    assert sg.rules() == before and _revokes(sg) == []
    r = sg("ssh-rules", FAKE_IP="198.51.100.99")  # the laptop moved: warn, still change nothing
    assert "!!! this laptop's IP 198.51.100.99/32 is NOT allowed: run allow-ip" in r.stdout
    assert sg.rules() == before and _revokes(sg) == []


def test_ssh_rules_shows_other_ingress_without_touching_it(sg, tmp_path):
    (tmp_path / "other.txt").write_text("-1\tNone\tNone\n")
    r = sg("ssh-rules", OTHER_RULES=str(tmp_path / "other.txt"))
    assert "other ingress rules (not managed by revoke-stale-ip" in r.stdout and "-1" in r.stdout


def test_revoke_removes_every_stale_32_and_keeps_current(sg):
    r = sg("revoke-stale-ip", "--yes")
    assert r.returncode == 0, r.stdout + r.stderr
    assert sg.rules() == [f"{ME}/32"]
    assert (
        all(f"removed: {c}" in r.stdout for c in STALE)
        and f"keep:   {ME}/32 (this laptop, current)" in r.stdout
    )
    assert "removed 3 stale /32 rule(s)" in r.stdout
    calls = _revokes(sg)
    assert len(calls) == 3 and all(f"--group-id {SG}" in c for c in calls) and not any(ME in c for c in calls)
    assert sg.rules(OTHER_SG) == ["203.0.113.10/32"]  # the other group is never touched
    r = sg("revoke-stale-ip", "--yes")  # idempotent: nothing left to remove
    assert r.returncode == 0 and "removed 0 stale" in r.stdout and len(_revokes(sg)) == 3


def test_revoke_never_removes_a_non_32_rule(sg):
    (sg.tmp / "rules" / SG).write_text(f"{ME}/32\n203.0.113.0/24\n0.0.0.0/0\n{STALE[0]}\n")
    r = sg("revoke-stale-ip", "--yes")
    assert r.returncode == 0 and sg.rules() == [f"{ME}/32", "203.0.113.0/24", "0.0.0.0/0"]
    assert (
        "keep:   203.0.113.0/24 (not a single /32" in r.stdout
        and "keep:   0.0.0.0/0 (not a single /32" in r.stdout
    )


@pytest.mark.parametrize(
    "setup,why",
    [
        ({"FAKE_IP": "198.51.100.99"}, "is not in owned-intel-ssh"),  # current IP not allowed: run allow-ip first
        ({"FAKE_IP": ""}, "could not read this laptop's public IP"),
        ({"FAKE_IP": "<html>error</html>"}, "could not read this laptop's public IP"),
        ({"sgs": ""}, "found 0"),
        ({"sgs": f"{SG}\tOwned Intelligence SSH only\towned-intel\t1\n{OTHER_SG}\tOwned Intelligence SSH only\towned-intel\t1\n"}, "found 2"),
        ({"sgs": f"{SG}\tsomeone else's group\towned-intel\t1\n"}, "is not the group launch created"),
        ({"sgs": f"{SG}\tOwned Intelligence SSH only\totherproject\t1\n"}, "but Project=otherproject"),
        ({"sgs": f"{SG}\tOwned Intelligence SSH only\tNone\t2\n"}, "has tags but Project=None"),  # N1: no fallback
        ({"sgs": f"{SG}\tOwned Intelligence SSH only\tNone\n"}, "could not read"),  # tag count missing
        ({"OI_HOST": "i-0aaa00000000000a1"}, "OI_HOST applies only to run, tail, status, sidecar, sync and bootstrap"),
    ],
)  # fmt: skip
@pytest.mark.parametrize("sub", ["revoke-stale-ip", "ssh-rules"])
def test_refusals_remove_nothing(sg, setup, why, sub):
    if sub == "ssh-rules" and setup.get("FAKE_IP") == "198.51.100.99":
        pytest.skip("ssh-rules warns instead (covered above)")
    before = sg.rules()
    env = dict(setup)
    if "sgs" in env:
        sg.sgs.write_text(env.pop("sgs"))
    r = sg(sub, *(["--yes"] if sub == "revoke-stale-ip" else []), **env)
    assert r.returncode == 1 and why in r.stdout + r.stderr, r.stdout + r.stderr
    assert sg.rules() == before and _revokes(sg) == []


def test_a_failed_revoke_is_reported_and_exits_nonzero(sg):
    r = sg("revoke-stale-ip", "--yes", FAKE_REVOKE_FAIL=STALE[1])
    assert r.returncode == 1 and f"!!! could not remove {STALE[1]}" in r.stdout
    assert sg.rules() == [f"{ME}/32", STALE[1]]  # the others were still removed


def test_untagged_group_still_found_by_description_and_launch_tags_new_groups(sg):
    sg.sgs.write_text(f"{SG}\tOwned Intelligence SSH only\tNone\t0\n")  # a group with no tags at all
    assert sg("revoke-stale-ip", "--yes").returncode == 0 and sg.rules() == [f"{ME}/32"]
    src = (ROOT / "ops/aws/oi-aws.sh").read_text()
    assert "ResourceType=security-group,Tags=[{Key=Project,Value=owned-intel}]" in src


def test_plan_only_without_yes(sg):
    before = sg.rules()
    r = sg("revoke-stale-ip")
    assert r.returncode == 0, r.stdout + r.stderr
    assert f"keep:   {ME}/32 (this laptop, current)" in r.stdout and all(
        f"remove: {c}" in r.stdout for c in STALE
    )
    assert "plan only: nothing removed. Re-run with --yes to remove 3 rule(s)." in r.stdout
    assert sg.rules() == before and _revokes(sg) == []


@pytest.mark.parametrize(
    "keep,ok", [(ME, True), (f"{ME}/32", True), ("203.0.113.10", False), ("10.0.0.1", False)]
)
def test_keep_must_equal_checkip(sg, keep, ok):
    before = sg.rules()
    r = sg("revoke-stale-ip", "--keep", keep, "--yes")
    if ok:
        assert r.returncode == 0 and sg.rules() == [f"{ME}/32"], r.stdout + r.stderr
    else:
        assert r.returncode == 1 and f"--keep {keep} is not this laptop's current IP ({ME}" in r.stdout
        assert sg.rules() == before and _revokes(sg) == []


@pytest.mark.parametrize("args", [["--force"], ["--yes", "extra"], ["--keep"]])
def test_unknown_or_incomplete_args_refuse(sg, args):
    before = sg.rules()
    r = sg("revoke-stale-ip", *args)
    assert r.returncode != 0 and sg.rules() == before and _revokes(sg) == []


def _authorized(sg):
    return (
        [c for c in sg.aws_log.read_text().splitlines() if "authorize-security-group-ingress" in c]
        if sg.aws_log.exists()
        else []
    )


@pytest.mark.parametrize("bad", ["", "<html>error</html>", "1.2.3"])
def test_allow_ip_fails_loudly_on_bad_checkip(sg, bad):
    r = sg("allow-ip", FAKE_IP=bad)
    assert r.returncode == 1 and "could not read this laptop's public IP" in r.stderr
    assert _authorized(sg) == []  # before (N3) it added "/32" silently
    r = sg("allow-ip")
    assert r.returncode == 0 and any(f"--cidr {ME}/32" in c for c in _authorized(sg))
