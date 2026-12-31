"""test_e25_s3up.py — e25_build.sh's upload check compares the sum of FILE sizes with S3's Total Size.
Why (16 Dec 2026, the live E25 run): the check used `du -sb`, which also counts each directory's own 4,096 bytes, so
a correct upload of a-v1-f/merged/ failed (S3 17,930,614,874 vs du 17,930,618,970). This runs the real s3up function
from the script with a stub `aws` on PATH: equal sizes pass, a short upload still fails."""

import re
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "ops/aws/e25_build.sh"


def _s3up_src() -> str:
    m = re.search(r"^s3up\(\) \{.*?^\}\n", SCRIPT.read_text(), re.S | re.M)
    assert m, "s3up() not found in e25_build.sh"
    return m.group(0)


def _run(tmp_path: Path, s3_total: int) -> subprocess.CompletedProcess:
    data = tmp_path / "merged"
    (data / "sub").mkdir(parents=True)
    (data / "a.bin").write_bytes(b"x" * 10)
    (data / "sub" / "b.bin").write_bytes(b"y" * 5)  # a subfolder: du would add its own block size
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    aws = bin_dir / "aws"
    aws.write_text(f'#!/usr/bin/env bash\n[[ $2 == ls ]] && echo "   Total Size: {s3_total}"\nexit 0\n')
    aws.chmod(0o755)
    prog = (
        'log() { echo "LOG $*"; }\ndie() { echo "DIE $*"; exit 1; }\nDRY=0\nOI_BUCKET=b\n'
        + _s3up_src()
        + f's3up "{data}" "a-v1-f/merged/"\n'
    )
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin"}
    return subprocess.run(["bash", "-c", prog], env=env, capture_output=True, text=True)


def test_file_sum_equal_to_s3_passes(tmp_path):
    r = _run(tmp_path, 15)
    assert r.returncode == 0 and "sizes match" in r.stdout, r.stdout + r.stderr


def test_short_upload_still_fails(tmp_path):
    r = _run(tmp_path, 14)
    assert r.returncode == 1 and "DIE S3 size 14 != local 15" in r.stdout, r.stdout + r.stderr
