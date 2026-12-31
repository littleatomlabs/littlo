"""oi-aws.sh launch reads this laptop's IP through my_ip (2026-12-11).

Why: allow-ip and launch use my_ip, so a bad checkip answer fails loudly instead of authorizing "/32". Only
allow-ip was tested: reverting launch to the raw `curl` left every test green. These tests replay `launch` under a
recording stub `aws` (full argv per call; nothing reaches AWS) and a stub `curl`, after an earlier
launch comparison script. The key file exists, so the only AWS calls are the ones after the IP check. They prove:
  1. a bad checkip answer (empty, HTML, IPv6, curl failure) makes launch exit 1 with ZERO aws calls;
  2. a good answer gives the expected authorize (project SG, <ip>/32, tcp 22) and run-instances arguments, in that order.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SG, AMI, IID, ME = "sg-0123456789abcdef0", "ami-0123456789abcdef0", "i-0aaa00000000000a1", "198.51.100.7"
AWS_STUB = (
    """#!/bin/bash
{ printf 'CALL'; for x in "$@"; do printf ' [%s]' "$x"; done; printf '\\n'; } >> "$AWS_LOG"
case "$*" in
  *describe-security-groups*--filters*) echo SG_ID ;;
  *describe-images*) echo AMI_ID ;;
  *run-instances*) echo IID ;;
  *describe-instances*) printf 'oi-infra\\t192.0.2.1\\tIID\\n' ;;
esac
exit 0
""".replace("SG_ID", SG)
    .replace("AMI_ID", AMI)
    .replace("IID", IID)
)


@pytest.fixture
def launch(tmp_path):
    code = tmp_path / "code"
    (code / "ops/aws/host").mkdir(parents=True)
    shutil.copy(ROOT / "ops/aws/oi-aws.sh", code / "ops/aws/oi-aws.sh")
    shutil.copy(ROOT / "ops/aws/host/oi-s3-sync.sh", code / "ops/aws/host/oi-s3-sync.sh")
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh/your-key-pair.pem").write_text(
        ""
    )  # key pair exists: no create-key-pair call before the IP check
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "aws").write_text(AWS_STUB)
    aws_log = tmp_path / "aws.log"

    def run(answer):
        curl = "#!/bin/bash\nexit 6\n" if answer is None else '#!/bin/bash\nprintf "%s\\n" "$FAKE_IP"\n'
        (bin_ / "curl").write_text(curl)
        for f in bin_.iterdir():
            f.chmod(0o755)
        env = {"PATH": f"{bin_}:/usr/bin:/bin", "HOME": str(home), "AWS_LOG": str(aws_log), "FAKE_IP": answer or "",
               "DRY_RUN": "0", "OI_INSTANCE_PROFILE": "oi-s3", "OI_BUCKET": "owned-intel-test", "OI_MAX_HOURS": "6"}  # fmt: skip
        r = subprocess.run(
            [str(code / "ops/aws/oi-aws.sh"), "--agent", "infra", "launch", "g6e.xlarge"],
            capture_output=True, text=True, env=env, timeout=30,
        )  # fmt: skip
        calls = aws_log.read_text().splitlines() if aws_log.exists() else []
        return r, calls

    return run


@pytest.mark.parametrize(
    "answer", ["", "<html>error</html>", "2001:db8::7", "1.2.3", None]
)  # None = curl fails
def test_bad_checkip_answer_makes_no_aws_call(launch, answer):
    r, calls = launch(answer)
    assert r.returncode == 1 and "could not read this laptop's public IP" in r.stderr, r.stdout + r.stderr
    assert calls == []  # before, launch went on and authorized "/32" (|| true hid it), then launched


def test_good_answer_authorizes_ip_32_then_launches(launch):
    r, calls = launch(ME + " ")  # trailing whitespace is trimmed
    assert r.returncode == 0, r.stdout + r.stderr
    auth = [c for c in calls if "[authorize-security-group-ingress]" in c]
    run = [c for c in calls if "[run-instances]" in c]
    assert auth == [f"CALL [--profile] [default] [--region] [us-east-1] [ec2] [authorize-security-group-ingress] "
                    f"[--group-id] [{SG}] [--protocol] [tcp] [--port] [22] [--cidr] [{ME}/32]"]  # fmt: skip
    assert len(run) == 1 and calls.index(auth[0]) < calls.index(run[0])
    for arg in (f"[--image-id] [{AMI}]", "[--instance-type] [g6e.xlarge]", "[--key-name] [your-key-pair]",
                f"[--security-group-ids] [{SG}]", "[--iam-instance-profile] [Name=oi-s3]",
                "[--instance-initiated-shutdown-behavior] [terminate]", "{Key=Agent,Value=infra}",
                "{Key=Project,Value=owned-intel}"):  # fmt: skip
        assert arg in run[0], arg
    assert "shutdown -h +360" in "\n".join(calls)  # user-data (multi-line) keeps the 6 h auto-terminate
