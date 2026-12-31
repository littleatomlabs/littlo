"""test_e25_build_exit.py — e25_build.sh's exit shutdown, whole-model skip and disk cleanup (E25 phi-4 relaunch delta).

Why (16–17 Dec 2026, the live E25 run):
- The Q8_0/Q4_K_M GGUFs (~15 GB a model) stayed on disk after each model, so the next model's 120 GB disk check
  failed (granite at 21:51 IST, phi-4 at 22:35 IST). clean_model now removes every local GGUF once S3 holds them and
  all of the model's gated steps are done.
- The job ended at 22:36 IST with no session watching, and the host idled 6.07 h (≈13.60 USD) until its 04:40 IST
  cap. The EXIT trap (arm_shutdown) now arms `shutdown -h +N` when the job ends for good: exit 0, or a failure on the
  run loop's last try.
- A relaunch on a new host restores runs/outputs/e25 from S3. A model whose three gated runs are written is skipped
  whole (all_gates_written), so it is never re-merged or re-uploaded over the S3 artefacts the ledger rows pin.
These run the real functions from the script (cut out by name) with a stub `sudo` on PATH; nothing is shut down."""

import re
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "ops/aws/e25_build.sh"
TEXT = SCRIPT.read_text()


def _fn(name: str) -> str:
    """The source of shell function NAME: a one-line `name() { ...; }` or a block ending at a line `}`."""
    one = re.search(rf"^{name}\(\) \{{.*\}}$", TEXT, re.M)
    block = re.search(rf"^{name}\(\) \{{\n.*?^\}}\n", TEXT, re.S | re.M)
    m = block or one
    assert m, f"{name}() not found in e25_build.sh"
    return m.group(0) + "\n"


HELPERS = 'log() { echo "LOG $*"; }\ndie() { echo "DIE $*"; exit 1; }\n' + _fn("done_or")


def _bash(
    tmp: Path, body: str, env_extra: dict | None = None, sudo_rc: int = 0
) -> subprocess.CompletedProcess:
    """Run BODY after the helpers and the functions under test, with a stub sudo that records its arguments."""
    bin_dir = tmp / "bin"
    bin_dir.mkdir(exist_ok=True)
    sudo = bin_dir / "sudo"
    sudo.write_text(f'#!/usr/bin/env bash\necho "$*" >> "{tmp}/sudo.calls"\nexit {sudo_rc}\n')
    sudo.chmod(0o755)
    prog = (
        HELPERS
        + "".join(_fn(n) for n in ("attempt_no", "arm_shutdown", "all_gates_written", "clean_model"))
        + body
    )
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(tmp)}
    env.update(env_extra or {})
    return subprocess.run(["bash", "-c", prog], env=env, capture_output=True, text=True)


def _vars(tmp: Path, dry: int = 0, shut: int = 10, tries: int = 5) -> str:
    return (
        f'DRY={dry}\nSHUT_MIN={shut}\nLOOP_TRIES={tries}\nJOBLOG="{tmp}/job.log"\nSCHED="{tmp}/scheduled"\n'
        f'W="{tmp}/w"\nOUTR="{tmp}/out"\n'
    )


def _log(tmp: Path, starts_before_done: int, starts_after_done: int) -> None:
    lines = ["2026-12-16T14:23:52Z e25 start (dry=0) adapters: x"] * starts_before_done
    lines += ["attempt 1 failed, resuming", "DONE"]
    lines += ["2026-12-17T08:00:00Z e25 start (dry=0) adapters: x"] * starts_after_done
    (tmp / "job.log").write_text("\n".join(lines) + "\n")


def _calls(tmp: Path) -> str:
    f = tmp / "sudo.calls"
    return f.read_text() if f.exists() else ""


# --- attempt_no -----------------------------------------------------------------------------------------------------


def test_attempt_no_counts_tries_since_the_last_done(tmp_path):
    _log(tmp_path, 3, 2)
    r = _bash(tmp_path, _vars(tmp_path) + "attempt_no\n")
    assert r.stdout.strip() == "2", r.stdout + r.stderr


def test_attempt_no_is_zero_without_a_log(tmp_path):
    r = _bash(tmp_path, _vars(tmp_path) + "attempt_no\n")
    assert r.stdout.strip() == "0", r.stdout + r.stderr


# --- arm_shutdown ---------------------------------------------------------------------------------------------------


def test_failure_before_the_last_try_arms_nothing(tmp_path):
    _log(tmp_path, 0, 2)
    r = _bash(tmp_path, _vars(tmp_path) + "arm_shutdown 1\n")
    assert "the loop retries" in r.stdout and _calls(tmp_path) == "", r.stdout


def test_failure_on_the_last_try_arms_the_shutdown(tmp_path):
    _log(tmp_path, 0, 5)
    r = _bash(tmp_path, _vars(tmp_path) + "arm_shutdown 1\n")
    assert _calls(tmp_path).startswith("-n shutdown -h +10"), r.stdout + _calls(tmp_path)
    assert "host shutdown armed in 10 min" in r.stdout


def test_success_arms_the_shutdown_on_any_try(tmp_path):
    _log(tmp_path, 0, 1)
    r = _bash(tmp_path, _vars(tmp_path) + "arm_shutdown 0\n")
    assert _calls(tmp_path).startswith("-n shutdown -h +10"), r.stdout


def test_unknown_try_counts_as_final(tmp_path):
    r = _bash(tmp_path, _vars(tmp_path) + "arm_shutdown 1\n")  # no job log: try 0
    assert _calls(tmp_path).startswith("-n shutdown -h +10"), r.stdout


def test_a_sooner_scheduled_shutdown_is_left_as_is(tmp_path):
    _log(tmp_path, 0, 1)
    (tmp_path / "scheduled").write_text("USEC=1000000\nWARN_WALL=1\nMODE=poweroff\n")  # epoch 1 s: long past
    r = _bash(tmp_path, _vars(tmp_path) + "arm_shutdown 0\n")
    assert "left as is" in r.stdout and _calls(tmp_path) == "", r.stdout


def test_a_later_scheduled_shutdown_is_moved_earlier(tmp_path):
    _log(tmp_path, 0, 1)
    (tmp_path / "scheduled").write_text(
        "USEC=99999999999000000\nMODE=poweroff\n"
    )  # year ~5138: the cap is later
    r = _bash(tmp_path, _vars(tmp_path) + "arm_shutdown 0\n")
    assert _calls(tmp_path).startswith("-n shutdown -h +10"), r.stdout


def test_dry_run_and_zero_minutes_never_arm(tmp_path):
    _log(tmp_path, 0, 5)
    r1 = _bash(tmp_path, _vars(tmp_path, dry=1) + "arm_shutdown 0\n")
    r2 = _bash(tmp_path, _vars(tmp_path, shut=0) + "arm_shutdown 1\n")
    assert _calls(tmp_path) == "", r1.stdout + r2.stdout
    assert "no shutdown armed" in r1.stdout and "no shutdown armed" in r2.stdout


def test_a_failed_sudo_is_reported_not_fatal(tmp_path):
    _log(tmp_path, 0, 1)
    r = _bash(tmp_path, _vars(tmp_path) + "arm_shutdown 0; echo AFTER\n", sudo_rc=1)
    assert "!!!" in r.stdout and "could not arm the exit shutdown" in r.stdout and "AFTER" in r.stdout, (
        r.stdout
    )


def test_the_exit_trap_passes_dies_status_on_the_last_try(tmp_path):
    """The real wiring: `trap 'arm_shutdown $?' EXIT` sees die's exit 1, and on try 5 of 5 arms the shutdown."""
    trap_line = re.search(r"^trap 'arm_shutdown \$\?' EXIT$", TEXT, re.M)
    assert trap_line, "the EXIT trap line is missing from e25_build.sh"
    _log(tmp_path, 0, 5)
    r = _bash(tmp_path, _vars(tmp_path) + trap_line.group(0) + '\ndie "disk"\n')
    assert r.returncode == 1 and "DIE disk" in r.stdout, r.stdout
    assert _calls(tmp_path).startswith("-n shutdown -h +10") and "rc=1" in _calls(tmp_path), (
        r.stdout + _calls(tmp_path)
    )


def test_the_trap_is_set_before_the_first_start_line():
    """Every try's start line (counted by attempt_no) comes after the trap, so no exit escapes it."""
    assert TEXT.index("trap 'arm_shutdown $?' EXIT") < TEXT.index('log "start (dry=$DRY)')


# --- all_gates_written + the whole-model skip -----------------------------------------------------------------------


def _plant_gates(tmp: Path, a: str, keys: tuple[str, ...]) -> None:
    for k in keys:
        d = tmp / "out" / f"{a}-{k}" / "gated"
        d.mkdir(parents=True)
        (d / "infer.json").write_text("{}")


def test_all_gates_written_needs_all_three(tmp_path):
    _plant_gates(tmp_path, "granite-stack-d", ("merged-bf16", "gguf-q8_0", "gguf-q4_k_m"))
    _plant_gates(tmp_path, "e22-phi4-stack-d", ("merged-bf16", "gguf-q8_0"))
    body = _vars(tmp_path) + (
        "all_gates_written granite-stack-d && echo GRANITE-ALL\nall_gates_written e22-phi4-stack-d || echo PHI4-NOT\n"
    )
    r = _bash(tmp_path, body)
    assert "GRANITE-ALL" in r.stdout and "PHI4-NOT" in r.stdout, r.stdout + r.stderr


def test_build_one_skips_a_finished_model_before_any_fetch():
    """The skip is build_one's first step after its header line: before the disk check, fetch, merge or upload."""
    m = re.search(r"^build_one\(\) \{\n.*?^\}\n", TEXT, re.S | re.M)
    assert m
    body = m.group(0)
    skip = body.index('if all_gates_written "$a"; then')
    assert skip < body.index('done_or "$a" fetch') < body.index("s3up")
    assert "return 0; fi" in body[skip : body.index("\n", skip)]


# --- clean_model ----------------------------------------------------------------------------------------------------


def _model_dir(tmp: Path, a: str, markers: tuple[str, ...]) -> Path:
    m = tmp / "w" / a
    (m / "gguf").mkdir(parents=True)
    (m / "base").mkdir()
    (m / "merged").mkdir()
    for q in ("BF16", "Q8_0", "Q4_K_M"):
        (m / "gguf" / f"Littlo-X-{q}.gguf").write_bytes(b"g")
    (m / "gguf" / "gguf.json").write_text("{}")
    (m / "merged" / "model-00001-of-00002.safetensors").write_bytes(b"s")
    (m / "merged" / "tokenizer.json").write_text("{}")
    (m / "base" / "model.safetensors").write_bytes(b"b")
    for k in markers:
        (m / f".done-{k}").touch()
    return m


ALL_DONE = ("up-merged", "up-gguf", "s4", "s6-q8_0", "s6-q4_k_m")


def test_clean_model_removes_every_gguf_once_all_is_done(tmp_path):
    m = _model_dir(tmp_path, "e22-phi4-stack-d", ALL_DONE)
    r = _bash(tmp_path, _vars(tmp_path) + "clean_model e22-phi4-stack-d\n")
    assert not list((m / "gguf").glob("*.gguf")), r.stdout
    assert (m / "gguf" / "gguf.json").exists()
    assert not (m / "base").exists() and not list((m / "merged").glob("*.safetensors"))
    assert (m / "merged" / "tokenizer.json").exists()
    assert "all GGUFs (BF16, Q8_0, Q4_K_M) removed" in r.stdout


def test_clean_model_keeps_everything_while_a_step_is_open(tmp_path):
    for missing in ALL_DONE:
        sub = tmp_path / missing
        sub.mkdir()
        m = _model_dir(sub, "a", tuple(k for k in ALL_DONE if k != missing))
        r = _bash(sub, _vars(sub) + "clean_model a\n")
        assert len(list((m / "gguf").glob("*.gguf"))) == 3 and (m / "base").exists(), (missing, r.stdout)


def test_clean_model_does_nothing_in_the_dry_run(tmp_path):
    m = _model_dir(tmp_path, "a", ALL_DONE)
    _bash(tmp_path, _vars(tmp_path, dry=1) + "clean_model a\n")
    assert len(list((m / "gguf").glob("*.gguf"))) == 3


def test_s6_dies_loudly_when_its_gguf_is_missing():
    """A missing Q8_0/Q4_K_M file for a step still to run fails the try (the loop retries) instead of passing ''."""
    assert 'die "$a: no local $Q GGUF for its S6 step' in TEXT
    assert 'done_or "$a" "s6-$q" && continue' in TEXT
