#!/usr/bin/env bash
# e25_build.sh — E25 release build S3–S6 on ONE GPU host (prereg/E25-fatura2-release-build.yaml, steps S3–S6;
# gates in the prereg). Started by `oi-aws.sh --agent train run e25-build bash ops/aws/e25_build.sh`.
#
# Why one resumable script: `oi-aws.sh run` re-runs a failed CMD up to 5 times inside tmux, so every step here is
# idempotent. A step writes $W/<adapter>/.done-<step> when it finishes and is skipped on a re-run; a gated run is never
# repeated (oi.e25.infer refuses when its infer.json exists: E25-ONCE). A failed PRE-CHECK is NOT retried by the loop:
# it prints "!!! E25-PRE FAIL", writes .stop-<artefact>, skips the rest of that model's chain that depends on it, and the
# script still exits 0 (a pre-check may be fixed only by a configuration change, which needs a person: E25-PRE).
#
# Per adapter, in order (stages: setup, then a-v1-f, granite-stack-d, e22-phi4-stack-d):
#   fetch   base snapshot at the pinned revision (safetensors + json/txt/jinja only, never *.py; no remote code) and the
#           adapter from s3://$OI_BUCKET/<storage_rel> (read only; under the train/ prefix for A-v1-f, the loop/ prefix for the other two)
#   merge   python -m oi.e25.merge (re-hash against the pinned list first) -> $W/<a>/merged; uploaded to
#           s3://$OI_BUCKET/train/e25/<a>/merged/
#   S4      oi.e25.infer precheck, then gated, for <a>-merged-bf16 with vLLM (stops that model's merged gate on PRE FAIL)
#   S5      oi.e25.gguf -> BF16, Q8_0, Q4_K_M; uploaded to s3://$OI_BUCKET/train/e25/<a>/gguf/
#   S6      precheck + gated for <a>-gguf-q8_0, then <a>-gguf-q4_k_m, with the pinned llama-server
#   clean   delete the base snapshot, the merged shards and every local GGUF (BF16, Q8_0, Q4_K_M) once S3 holds them
#           (verified by `aws s3 ls` sizes) and the model's gated runs are written, so the 200 GB root volume holds one
#           model at a time. 16 Dec: the Q8_0/Q4_K_M files (~15 GB a model) stayed on disk and the next model's
#           120 GB disk check failed (granite at 21:51 IST, phi-4 at 22:35 IST)
# Skip    a model whose three gated runs are all written (runs/outputs/e25/<a>-*/gated/infer.json, restored from S3 on a
#         new host) is skipped whole: no fetch, merge, upload or clean. A re-upload would overwrite the S3 artefacts
#         whose sha256 the ledger rows hold. E25_ONLY on a relaunch is the first guard; this is the second.
# Exit    when the job ends for good (exit 0, or a failure on the run loop's last attempt), the EXIT trap arms
#         `shutdown -h +E25_SHUTDOWN_AFTER_MIN` (default 10, 0 = off). The host terminates
#         (instance-initiated-shutdown-behavior) instead of idling to the OI_MAX_HOURS cap. 16–17 Dec: the job
#         ended at 22:36 IST with no session watching, and the host idled 6.07 h ≈ 13.60 USD to its 04:40 IST cap.
# Outputs for the laptop go to ~/oi/code/runs/outputs/e25/ (copied by `oi-aws.sh pull` and the S3 sync); this script writes
# NO manifest and reads NO score: scoring, manifests and gate files are made on the laptop (oi.e25.score) after the pull.
# Dev only (test-split rule): the host holds the train/dev export only (scripts/e19_stage_data.sh), never test.
# Log: ~/oi/logs/e25-build.log (oi-aws.sh tail e25-build); each step's own log under $W/<a>/logs/.
# Env: E25_ONLY="a-v1-f ..." limits the adapters; E25_DRY=1 = the laptop dry-run (tiny models already in $W, no S3, no
#      fetch, engine hf for merged, Metal llama.cpp; never arms a shutdown). E25_SHUTDOWN_AFTER_MIN (default 10; 0 = off),
#      E25_LOOP_TRIES (default 5 = the `oi-aws.sh run` loop's tries), E25_JOB_LOG (default ~/oi/logs/e25-build.log).
set -uo pipefail

CODE=${E25_CODE:-$HOME/oi/code}
W=${E25_WORK:-$HOME/oi/e25}
OUTR=${E25_OUTR:-$CODE/runs/outputs/e25}
LLAMA=$W/llama.cpp
CONV=$W/convvenv/bin/python
DRY=${E25_DRY:-0}
USD_PER_H=${E25_USD_PER_H:-2.242}   # g6e.2xlarge on-demand us-east-1, as the E22 s43 dev manifest; re-checked at launch
LLAMA_COMMIT=7b923e60af99239b876f33c192b736623ab573cf   # = oi.e25.spec.LLAMA_CPP (v1.2.0, b13368)
ADAPTERS=${E25_ONLY:-"a-v1-f granite-stack-d e22-phi4-stack-d"}
PY=${E25_PY:-"$HOME/.local/bin/uv run --no-sync python"}
SHUT_MIN=${E25_SHUTDOWN_AFTER_MIN:-10}
LOOP_TRIES=${E25_LOOP_TRIES:-5}   # = `for i in 1 2 3 4 5` in the `oi-aws.sh run` loop wrapper
JOBLOG=${E25_JOB_LOG:-$HOME/oi/logs/e25-build.log}
SCHED=${E25_SCHED_FILE:-/run/systemd/shutdown/scheduled}   # systemd's pending shutdown (USEC=<epoch µs>); tests point it elsewhere
[[ -f /etc/oi/s3.env ]] && source /etc/oi/s3.env
mkdir -p "$W" "$OUTR"

log() { echo "$(date -u +%FT%TZ) e25 $*"; }
die() { echo "!!! $(date -u +%FT%TZ) e25 FAIL: $*"; exit 1; }   # the run loop retries; done steps are skipped
done_or() { [[ -f $W/$1/.done-$2 ]]; }
mark() { touch "$W/$1/.done-$2"; log "$1 $2 done"; }
s3up() {  # s3up <local> <s3 rel under train/e25/> : upload and verify the total size
  [[ $DRY == 1 ]] && { log "dry: no upload of $1"; return 0; }
  [[ -n ${OI_BUCKET:-} ]] || die "no OI_BUCKET (/etc/oi/s3.env)"
  aws s3 cp --recursive --only-show-errors "$1" "s3://$OI_BUCKET/train/e25/$2" || die "upload $1"
  # local size = the sum of the FILE sizes, as S3's Total Size is; `du -sb` also counts each directory's own 4,096
  # bytes, so it never matched (16 Dec: a-v1-f/merged/ was 17,930,614,874 in files and on S3, 17,930,618,970 by du)
  local l r; l=$(python3 -c 'import os, sys; print(sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(sys.argv[1]) for f in fs))' "$1")
  r=$(aws s3 ls --recursive --summarize "s3://$OI_BUCKET/train/e25/$2" | awk '/Total Size/{print $3}')
  [[ $l == "$r" ]] || die "S3 size $r != local $l for $2"
  log "uploaded $2 ($r bytes, sizes match)"
}

base_of() { case $1 in a-v1-f) echo "Qwen/Qwen3.5-9B c202236235762e1c871ad0ccb60c8ee5ba337b9a";;
  granite-stack-d) echo "ibm-granite/granite-4.2-8b a7042144125ce5ae64f89610e8289647fc000b9a";;
  e22-phi4-stack-d) echo "microsoft/phi-4 2db69c1c3e91a05d2c64a3185acfbaf36f744e25";; esac; }
# attempt_no: which try of the current `oi-aws.sh run` this is. Each `run` writes this script's "e25 start" line once per
# try and ends with one ^DONE line, so it is the count of start lines after the log's last ^DONE (a new `run` on the same
# host counts from 1 again). It prints 0 when the log is missing or unreadable.
attempt_no() { awk '/^DONE/{n=0} / e25 start \(dry=/{n++} END{print n+0}' "$JOBLOG" 2>/dev/null || echo 0; }

# arm_shutdown RC (the EXIT trap): arm `shutdown -h +SHUT_MIN` when this exit ends the job: RC 0 (the loop stops), or a
# failure on try LOOP_TRIES (the loop gives up). Then the loop's final S3 sync and DONE line run within those minutes.
# A failure before the last try only logs: the loop retries. An unknown try number (0) counts as final, so a host
# never idles because the log was unreadable. It only ever moves the shutdown earlier: if one is already scheduled at or
# before now + SHUT_MIN (the OI_MAX_HOURS cap near its end), it is left as is. Never in the dry-run or with SHUT_MIN 0.
arm_shutdown() {
  local rc=$1 n; n=$(attempt_no)
  if [[ $DRY == 1 || $SHUT_MIN == 0 ]]; then log "exit rc=$rc try $n/$LOOP_TRIES: no shutdown armed (dry-run or E25_SHUTDOWN_AFTER_MIN=0)"; return 0; fi
  if [[ $rc != 0 ]] && (( n > 0 && n < LOOP_TRIES )); then log "exit rc=$rc on try $n/$LOOP_TRIES: the loop retries; no shutdown armed"; return 0; fi
  local want have; want=$(( $(date +%s) + SHUT_MIN * 60 )); have=$(sed -n 's/^USEC=//p' "$SCHED" 2>/dev/null)
  if [[ $have =~ ^[0-9]+$ ]] && (( have / 1000000 <= want )); then
    log "exit rc=$rc try $n/$LOOP_TRIES: job over; a shutdown is already scheduled sooner (epoch $(( have / 1000000 )) <= $want); left as is"; return 0
  fi
  if sudo -n shutdown -h +"$SHUT_MIN" "e25 job over (rc=$rc)" > /dev/null 2>&1; then
    log "exit rc=$rc try $n/$LOOP_TRIES: job over; host shutdown armed in $SHUT_MIN min (the instance terminates)"
  else
    echo "!!! $(date -u +%FT%TZ) e25 could not arm the exit shutdown (sudo shutdown failed); only the OI_MAX_HOURS cap stands"
  fi
}

# all_gates_written A: true when A's three gated runs (merged bf16, Q8_0, Q4_K_M) all have infer.json under OUTR
all_gates_written() { local k; for k in merged-bf16 gguf-q8_0 gguf-q4_k_m; do [[ -f $OUTR/$1-$k/gated/infer.json ]] || return 1; done; }

# clean_model A: once S3 holds merged/ and gguf/ and all of A's gated steps are done, drop A's base, merged shards and
# EVERY local GGUF (nothing later reads them; S3 has them, size-checked by s3up). Not in the dry-run (it reuses $W).
clean_model() {
  local a=$1
  [[ $DRY != 1 ]] || return 0
  done_or "$a" up-merged && done_or "$a" up-gguf && done_or "$a" s4 && done_or "$a" s6-q8_0 && done_or "$a" s6-q4_k_m || return 0
  rm -rf "$W/$a/base"; rm -f "$W/$a/gguf/"*.gguf
  log "$a local base + all GGUFs (BF16, Q8_0, Q4_K_M) removed (on S3: merged/, gguf/)"
  find "$W/$a/merged" -name '*.safetensors' -delete 2>/dev/null; log "$a merged shards removed locally (tokenizer files kept)"
}

store_of() { $PY -c "from oi.e25.spec import ADAPTERS; print(ADAPTERS['$1'].storage_rel)"; }

setup() {  # llama.cpp at the pinned commit (git, so --version names the commit) + the converter venv
  mkdir -p "$W/setup"
  if [[ ! -f $W/setup/.done-llama ]]; then
    if [[ $DRY != 1 ]]; then
      rm -rf "$LLAMA"; git clone -q https://github.com/ggml-org/llama.cpp "$LLAMA" || die "clone llama.cpp"
      git -C "$LLAMA" checkout -q "$LLAMA_COMMIT" || die "checkout $LLAMA_COMMIT"
      cmake -S "$LLAMA" -B "$LLAMA/build" -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF \
        -DLLAMA_BUILD_TESTS=OFF > "$W/setup/cmake.log" 2>&1 || die "cmake (see $W/setup/cmake.log)"
      cmake --build "$LLAMA/build" --target llama-server llama-quantize -j "$(nproc)" >> "$W/setup/cmake.log" 2>&1 \
        || die "llama.cpp build (see $W/setup/cmake.log)"
    fi
    [[ $(git -C "$LLAMA" rev-parse HEAD 2>/dev/null || echo "$LLAMA_COMMIT") == "$LLAMA_COMMIT" ]] || die "llama.cpp HEAD != pin"
    "$LLAMA/build/bin/llama-server" --version 2>&1 | grep '^version' | tee "$W/setup/llama-version.txt"
    touch "$W/setup/.done-llama"
  fi
  if [[ ! -f $W/setup/.done-conv ]]; then
    [[ $DRY == 1 ]] || {
      ~/.local/bin/uv venv -q -p 3.13 "$W/convvenv" && \
      VIRTUAL_ENV=$W/convvenv ~/.local/bin/uv pip install -q --index-strategy unsafe-best-match \
        -r "$LLAMA/requirements/requirements-convert_hf_to_gguf.txt" && \
      VIRTUAL_ENV=$W/convvenv ~/.local/bin/uv pip install -q -e "$LLAMA/gguf-py"; } || die "converter venv"
    "$CONV" -c "import importlib.metadata as m;print({p:m.version(p) for p in ('torch','transformers','numpy','gguf')})" \
      | tee "$W/setup/conv-versions.txt"
    touch "$W/setup/.done-conv"
  fi
}

precheck_then_gated() {  # <adapter> <model key> <artefact path> <engine>
  local a=$1 key=$2 art=$3 eng=$4 extra=() dryflag=()
  [[ -f $W/$a/.stop-$key ]] && { log "$key stopped earlier (PRE FAIL); skipped"; return 1; }
  [[ -f $OUTR/$key/gated/infer.json ]] && { log "$key gated run exists; skipped (E25-ONCE)"; return 0; }
  [[ $eng == llama ]] && extra=(--llama-bin "$LLAMA/build/bin")
  [[ $DRY == 1 ]] && dryflag=(--dry-run)   # the dry-run's gated runs may be cut to E25_DRY_LIMIT docs; pre-checks never
  [[ $DRY == 1 && $eng == vllm ]] && eng=hf
  local common=(--artefact "$art" --tokenizer-dir "$W/$a/merged" --engine "$eng" --usd-per-h "$USD_PER_H"
                --out-root "$OUTR" "${extra[@]}")
  if [[ ! -f $W/$a/.pre-ok-$key && ! -f $W/$a/.wait-b-$key ]]; then
    (cd "$CODE" && $PY -m oi.e25.infer precheck "$key" "${common[@]}" "${dryflag[@]}") > "$W/$a/logs/$key-precheck.log" 2>&1 \
      || die "$key precheck crashed (see $W/$a/logs/$key-precheck.log)"
    local last; last=$(ls -d "$OUTR/$key"/precheck-* | sort -t- -k2 -n | tail -1)
    local verdict; verdict=$($PY -c "
import json,sys; c=json.load(open('$last/infer.json'))['checks']
a=c['a']['pass']; b=c['b']['pass']; cc=c['c']['covers']
print('ok' if a and b and cc else ('b-only' if a and cc else 'fail'))")
    log "$key pre-check $(basename "$last"): $verdict"
    if [[ $verdict == fail ]]; then
      echo "!!! E25-PRE FAIL $key (a or c): configuration fix needed; this artefact is stopped. See $last/infer.json"
      touch "$W/$a/.stop-$key"; return 1
    fi
    if [[ $verdict == b-only ]]; then
      touch "$W/$a/.wait-b-$key"
    else
      : > "$W/$a/.pre-ok-$key"
    fi
  fi
  # prereg n16: (a) and (c) passed, (b) did not. A person reads the sample outputs; if they find no configuration fault
  # (the model itself loops), they write the reason into $W/<a>/b-no-config-fault-<key>.txt and re-run this script:
  # the artefact then goes to its gated run as it is, the reason recorded in infer.json. Per artefact, never global.
  if [[ -f $W/$a/.wait-b-$key && ! -f $W/$a/.pre-ok-$key ]]; then
    local why=$W/$a/b-no-config-fault-$key.txt
    if [[ ! -s $why ]]; then
      echo "!!! E25-PRE (b) FAIL $key: limit hits on the sample. Check for a configuration fault; if none, write the reason"
      echo "!!!   to $why and re-run (prereg n16). This artefact waits; the others go on."
      return 1
    fi
    cp "$why" "$W/$a/.pre-ok-$key"; log "$key: prereg n16 reason recorded ($(head -c 120 "$why"))"
  fi
  [[ -s $W/$a/.pre-ok-$key ]] && common+=(--b-no-config-fault "$(cat "$W/$a/.pre-ok-$key")")
  [[ $DRY == 1 && -n ${E25_DRY_LIMIT:-} ]] && dryflag+=(--limit "$E25_DRY_LIMIT")
  (cd "$CODE" && $PY -m oi.e25.infer gated "$key" "${common[@]}" "${dryflag[@]}") > "$W/$a/logs/$key-gated.log" 2>&1 \
    || die "$key gated run crashed before infer.json (see $W/$a/logs/$key-gated.log); the loop retries it"
  log "$key gated run written ($OUTR/$key/gated); NOT scored here"
}

build_one() {
  local a=$1; mkdir -p "$W/$a/logs"
  read -r repo rev <<< "$(base_of "$a")"
  log "== $a: $repo @$rev"
  if all_gates_written "$a"; then log "$a: all three gated runs written (E25-ONCE); skipped whole: no fetch, merge, upload or clean"; return 0; fi
  if ! done_or "$a" fetch; then
    if [[ $DRY != 1 ]]; then
      local free; free=$(df -BG --output=avail "$W" | tail -1 | tr -dc 0-9)
      (( free >= 120 )) || die "only ${free} GB free on $W (need 120 for one model)"
      $PY -c "
from huggingface_hub import snapshot_download
p = snapshot_download('$repo', revision='$rev', local_dir='$W/$a/base',
    allow_patterns=['*.safetensors','*.json','*.txt','*.jinja','tokenizer*'], ignore_patterns=['*.py','*.bin','*.pt','*.pth'])
print(p)" > "$W/$a/logs/fetch-base.log" 2>&1 || die "base download"
      find "$W/$a/base" -name '*.py' | grep -q . && die "a .py file reached the base snapshot"
      aws s3 cp --recursive --only-show-errors "s3://$OI_BUCKET/$(store_of "$a")" "$W/$a/adapter/" || die "adapter download"
    fi
    mark "$a" fetch
  fi
  if ! done_or "$a" merge; then
    rm -rf "$W/$a/merged" "$W/$a/.merged.adapter-verified"
    local mx=(); [[ $DRY == 1 ]] && mx=(--dry-run --hashes-json "$W/$a/adapter-hashes.json" --expect-lora "$(cat "$W/$a/lora-params")")
    (cd "$CODE" && $PY -m oi.e25.merge "$a" --base-dir "$W/$a/base" --adapter-dir "$W/$a/adapter" --out "$W/$a/merged" "${mx[@]}") \
      > "$W/$a/logs/merge.log" 2>&1 || die "$a merge (see $W/$a/logs/merge.log)"
    mkdir -p "$OUTR/$a"; cp "$W/$a/merged.merge.json" "$OUTR/$a/merge.json"
    mark "$a" merge
  fi
  done_or "$a" up-merged || { s3up "$W/$a/merged" "$a/merged/"; mark "$a" up-merged; }
  # free disk as soon as S3 holds a copy, not only after every gate: nothing after the merge reads base/
  if [[ $DRY != 1 && -d $W/$a/base ]] && done_or "$a" up-merged; then
    rm -rf "$W/$a/base"; log "$a local base removed (merged/ verified on S3)"
  fi
  done_or "$a" s4 || { precheck_then_gated "$a" "$a-merged-bf16" "$W/$a/merged" vllm && mark "$a" s4; }
  if ! done_or "$a" gguf; then
    rm -rf "$W/$a/gguf"
    (cd "$CODE" && $PY -m oi.e25.gguf "$a" --merged "$W/$a/merged" --llama "$LLAMA" --conv-python "$CONV" --out "$W/$a/gguf" \
      $([[ $DRY == 1 ]] && echo --dry-run)) > "$W/$a/logs/gguf.log" 2>&1 || die "$a gguf (see $W/$a/logs/gguf.log)"
    cp "$W/$a/gguf/gguf.json" "$OUTR/$a/gguf.json"
    mark "$a" gguf
  fi
  done_or "$a" up-gguf || { s3up "$W/$a/gguf" "$a/gguf/"; mark "$a" up-gguf; }
  # Q8_0/Q4_K_M are quantised from the BF16 GGUF in the gguf step; nothing later reads it
  if [[ $DRY != 1 ]] && done_or "$a" up-gguf; then rm -f "$W/$a/gguf/"*-BF16.gguf; fi
  # merged/ is read only by S4 (vLLM): drop its shards once S4 is done and S3 holds them
  if [[ $DRY != 1 ]] && done_or "$a" up-merged && done_or "$a" s4; then
    find "$W/$a/merged" -name '*.safetensors' -delete
  fi
  for q in q8_0 q4_k_m; do
    local Q; Q=$(tr a-z A-Z <<< "$q"); local f
    # the file is looked up only for a step still to run: after clean_model it is gone, and a done step needs nothing
    done_or "$a" "s6-$q" && continue
    f=$(ls "$W/$a/gguf/"*"-$Q.gguf" 2>/dev/null) || die "$a: no local $Q GGUF for its S6 step (gguf step done, file missing)"
    precheck_then_gated "$a" "$a-gguf-$q" "$f" llama && mark "$a" "s6-$q"
  done
  clean_model "$a"
  log "== $a finished this pass"
}

trap 'arm_shutdown $?' EXIT
log "start (dry=$DRY) adapters: $ADAPTERS; code sha $(cat "$CODE/.oi_git_sha" 2>/dev/null || git -C "$CODE" rev-parse HEAD)"
setup
for a in $ADAPTERS; do build_one "$a"; done
log "all adapters passed through; see '!!!' lines above for anything stopped"
echo "E25_BUILD_DONE"
