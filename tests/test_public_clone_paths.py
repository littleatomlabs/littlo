"""test_public_clone_paths.py — the REPRODUCE entry points find their files in a clone with no project folder above it.
Why: `fatura_io export` once fell back to a CLAUDE.md lookup even with OI_DATA_DIR set, so it worked
only inside the private project. This copies oi/ to a temp folder OUTSIDE the project tree and, in a fresh python with
OI_DATA_DIR set and the FATURA2 data stubbed, runs each entry point's path handling: the data loaders, the train/dev and
test export folders, `export()` itself, the SFT data root and the E19 spend meter (OI_SPEND_DIR)."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

PROBE = r"""
import json, os, sys
from pathlib import Path
d = Path(os.environ["OI_DATA_DIR"])
from oi.data import cord, fatura
from oi.train import fatura_io, sft
out = {
    "fatura_dir": str(fatura.fatura_dir()),
    "cord_dir": str(cord.data_dir()),
    "export_dir": str(fatura_io.export_dir()),
    "test_dir": str(fatura_io.guarded_test_dir()),
    "sft_root": str(sft.data_root()),
}
class Ex:  # one stub row per split, the fields _row() reads
    def __init__(self, s):
        self.doc_id, self.split, self.layout, self.text, self.target, self.meta = f"T1_{s}", s, "T1", "x", {}, {}
fatura.verify_files = lambda *a, **k: None
fatura.load_split = lambda s, *a, **k: [Ex(s)]
def no_root():
    raise AssertionError("default_root() used although OI_DATA_DIR is set")
fatura_io.default_root = no_root
out["export"] = str(fatura_io.export())
os.environ["OI_SPEND_DIR"] = str(d / "spend")
from oi.e19 import run_api
out["meter_dir"] = str(run_api.spend_meter_dir())
del os.environ["OI_SPEND_DIR"]
try:
    run_api.project_root()
    out["project_root"] = "found"
except FileNotFoundError as e:
    out["project_root"] = str(e)
print(json.dumps(out))
"""


def test_entry_points_use_oi_data_dir_outside_the_project(tmp_path):
    clone = tmp_path / "clone"
    shutil.copytree(REPO / "oi", clone / "oi", ignore=shutil.ignore_patterns("__pycache__"))
    assert not any((p / "CLAUDE.md").exists() for p in clone.parents), "temp dir must be outside the project"
    data = tmp_path / "data"
    data.mkdir()
    env = {**os.environ, "OI_DATA_DIR": str(data), "PYTHONPATH": str(clone)}
    env.pop("OI_SPEND_DIR", None)
    r = subprocess.run([sys.executable, "-c", PROBE], cwd=clone, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got["fatura_dir"] == str(data / "fatura")
    assert got["cord_dir"] == str(data / "cord")
    assert got["export_dir"] == got["export"] == str(data / "train-e19")
    assert got["test_dir"] == str(data / "train-e19-test")
    assert got["sft_root"] == str(data)
    assert json.loads((data / "train-e19" / "export.json").read_text())["n_docs"] == {"train": 1, "dev": 1}
    assert not (data / "train-e19" / "test.jsonl").exists()
    assert got["meter_dir"] == str(data / "spend")  # the env var is honoured, not just named
    assert "OI_SPEND_DIR" in got["project_root"]


def test_without_oi_data_dir_the_error_names_it_not_the_project(tmp_path):
    """Loop's clean-room D5: outside the project with no OI_DATA_DIR, each loader stops and says to set OI_DATA_DIR,
    with no mention of the private project's CLAUDE.md marker."""
    clone = tmp_path / "clone"
    shutil.copytree(REPO / "oi", clone / "oi", ignore=shutil.ignore_patterns("__pycache__"))
    probe = (
        "import json\n"
        "from oi.data import cord, fatura\n"
        "from oi.train import fatura_io, sft\n"
        "out = {}\n"
        "for name, f in [('fatura', fatura.fatura_dir), ('cord', cord.data_dir),\n"
        "                ('export', fatura_io.export_dir), ('sft', sft.data_root)]:\n"
        "    try:\n"
        "        f(); out[name] = 'no error'\n"
        "    except FileNotFoundError as e:\n"
        "        out[name] = str(e)\n"
        "print(json.dumps(out))\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "OI_DATA_DIR"} | {"PYTHONPATH": str(clone)}
    r = subprocess.run([sys.executable, "-c", probe], cwd=clone, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    for name, msg in json.loads(r.stdout.strip().splitlines()[-1]).items():
        assert "OI_DATA_DIR" in msg and "CLAUDE.md" not in msg, (name, msg)
