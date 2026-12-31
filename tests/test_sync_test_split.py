"""`oi-aws.sh sync` never puts test-split data or pulled host outputs on a host (2026-12-11).

Why (test-set hygiene): test gold and test predictions stay on the laptop. Two holes:
  S1. data/cord/slim/ holds the CORD test parquet next to train/validation, and `sync` copied the folder whole, so every
      host received test gold. It is now an allowlist (train-*, validation-*), and a stale test file is deleted.
  S2. the code rsync excluded runs/outputs but not runs/aws/, where `pull` puts host outputs (test-pass predictions
      included). The next sync would have carried them to every host. runs/aws/ is now excluded.
The test runs the REAL rsync, with the remote `ubuntu@ip:path` mapped to a local "host" folder (stub rsync/ssh/aws on
PATH; nothing touches AWS), and fails if any test-named file or anything under runs/aws arrives.
"""

import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# rsync stub: drop `-e <ssh>` and map `ubuntu@<ip>:<path>` to $FAKE_HOST/<path>, then run the real rsync
RSYNC_STUB = r"""#!/bin/bash
args=()
while [ $# -gt 0 ]; do
  case "$1" in
    -e) shift ;;
    ubuntu@*:*) args+=("$FAKE_HOST/${1#*:}") ;;
    *) args+=("$1") ;;
  esac
  shift
done
exec "$REAL_RSYNC" "${args[@]}"
"""
AWS_STUB = """#!/bin/bash
case "$*" in
  *describe-instances*PublicIpAddress*) printf 'oi-infra\\t192.0.2.1\\ti-1\\n' ;;
esac
exit 0
"""
SSH_STUB = '#!/bin/bash\nprintf "%s\\n" "${@: -1}" >> "$SSH_LOG"\n'


def _touch(p: Path, text: str = "x") -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def test_sync_sends_no_test_split_data_and_no_pulled_outputs(tmp_path):
    proj = tmp_path / "proj"
    code = proj / "code"
    (proj / "CLAUDE.md").parent.mkdir(parents=True)
    (proj / "CLAUDE.md").write_text("# fake project root\n")
    shutil.copy(ROOT / "ops/aws/oi-aws.sh", _mk(code / "ops/aws") / "oi-aws.sh")
    shutil.copy(ROOT / "ops/aws/host/oi-s3-sync.sh", _mk(code / "ops/aws/host") / "oi-s3-sync.sh")
    _touch(code / "oi/model.py")
    _touch(code / "runs/manifests/E19-x.json", "{}")
    _touch(code / "runs/aws/oi-infra/i-9/outputs/test_preds.jsonl")  # pulled test-pass predictions (S2)
    _touch(code / "runs/aws/oi-infra/i-9/manifests/E19-y.json", "{}")
    slim = proj / "data/cord/slim"
    for name in (
        "train-00000-of-00004.parquet",
        "validation-00000-of-00001.parquet",
        "test-00000-of-00001.parquet",
    ):
        _touch(slim / name)
    host = tmp_path / "host"
    _touch(host / "oi/data/cord/slim/test-stale-from-an-older-sync.parquet")  # must be removed (S1)
    _mk(host / "oi/code")

    bin_ = _mk(tmp_path / "bin")
    for name, body in (("rsync", RSYNC_STUB), ("aws", AWS_STUB), ("ssh", SSH_STUB)):
        (bin_ / name).write_text(body)
        (bin_ / name).chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{bin_}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "DRY_RUN": "0",
        "FAKE_HOST": str(host),
        "REAL_RSYNC": shutil.which("rsync"),
        "SSH_LOG": str(tmp_path / "ssh.log"),
        "OI_BUCKET": "test-bucket",
    }
    r = subprocess.run(
        [str(code / "ops/aws/oi-aws.sh"), "--agent", "infra", "sync"], capture_output=True, text=True, env=env
    )
    assert r.returncode == 0, r.stdout + r.stderr

    arrived = [p.relative_to(host).as_posix() for p in host.rglob("*") if p.is_file()]
    assert not [p for p in arrived if "test" in Path(p).name.lower()], (
        arrived
    )  # S1: no test-split file on the host
    assert not [p for p in arrived if p.startswith("oi/code/runs/aws")], arrived  # S2: no pulled host outputs
    # and the allowed files did arrive (the sync still works)
    assert "oi/data/cord/slim/train-00000-of-00004.parquet" in arrived
    assert "oi/data/cord/slim/validation-00000-of-00001.parquet" in arrived
    assert "oi/code/oi/model.py" in arrived and "oi/code/runs/manifests/E19-x.json" in arrived


def _mk(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p
