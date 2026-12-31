#!/usr/bin/env bash
# e19_queue.sh — E19 job queue for ONE g6e instance (1x L40S): for each config, train (resumable), then run dev
# inference for every adapter it produced. Same design as E12's queue, for FATURA2
# (E19): oi.train.sft with `dataset: fatura`, then oi.train.infer_fatura (no input order: one
# rendering). Idempotent: a finished adapter is not retrained (sft.py also resumes from its latest checkpoint), and an
# adapter whose infer.json exists is not re-run. Scoring happens on the laptop (oi.train.score_fatura).
# Epoch adapters: configs with `save_epoch_adapters: true` (the seed-42 grid run) leave adapter-ep1..ep3; each is scored
# on dev (run tag <run_tag>-ep<N>-dev). Seed runs score their final `adapter` (<run_tag>-dev).
# The test pass never runs from this script: it goes through `oi-aws.sh run --test` (run-once) after the guard.
# Env: E19_PRICE (USD/h, default g6e.xlarge 1.861, AWS price list), E19_SPLIT (dev; `train` only for the smoke),
#      E19_LIMIT (0 = all docs; smoke only), OI_DATA_DIR and OI_BUCKET (set by oi-aws.sh run).
# Usage (instance, ~/oi/code): scripts/e19_queue.sh configs/e19_<a>.yaml [configs/e19_<b>.yaml ...]
set -uo pipefail
PRICE=${E19_PRICE:-1.861}
SPLIT=${E19_SPLIT:-dev}
LIMIT=${E19_LIMIT:-0}
UV=~/.local/bin/uv
CKPT=${OI_CKPT_DIR:-$HOME/oi/ckpt}
[[ "$SPLIT" == test ]] && { echo "refusing: the E19 test pass is not run from the queue (oi-aws.sh run --test)"; exit 1; }
# Qwen3.5 trains on its slow PyTorch path without flash-linear-attention; it is locked as the extra `fla`,
# so the host must be synced with OI_EXTRAS="--extra gpu --extra train --extra fla". Refuse to start without it.
$UV pip show -q flash-linear-attention >/dev/null 2>&1 \
  || { echo "refusing: flash-linear-attention missing (sync with OI_EXTRAS='--extra gpu --extra train --extra fla')"; exit 1; }
echo "env: $($UV pip list 2>/dev/null | grep -iE '^(torch|transformers|peft|vllm|bitsandbytes|flash-linear-attention|fla-core) ' | tr -s ' ' | paste -sd ';' -)"
fail=0
for cfg in "$@"; do
  tag=$(grep '^run_tag:' "$cfg" | awk '{print $2}')
  rank=$(grep '^lora_r:' "$cfg" | awk '{print $2}')
  if [[ ! -f $CKPT/$tag/adapter/adapter_config.json ]]; then
    echo "== train $tag ($(date -u +%FT%TZ))"
    $UV run --no-sync python -m oi.train.sft "$cfg" || { echo "TRAIN_FAILED $tag"; fail=1; continue; }
  fi
  if grep -q '^save_epoch_adapters: true' "$cfg"; then
    adapters=$(ls -d "$CKPT/$tag"/adapter-ep* 2>/dev/null | sort -V)
  else
    adapters=$CKPT/$tag/adapter
  fi
  for ad in $adapters; do
    suffix=$(basename "$ad" | sed -e 's/^adapter-//' -e 's/^adapter$//')
    rt="$tag${suffix:+-$suffix}-$SPLIT"
    [[ -f runs/outputs/$rt/infer.json ]] && { echo "skip $rt (done)"; continue; }
    echo "== infer $rt ($(date -u +%FT%TZ))"
    # The label must name where oi.train.sft.s3_sync really uploads: s3://<bucket>/<agent>/<tag>/ (
    # until this fix it read .../train/adapters/<tag>/, an empty prefix: runs/manifests/corrections/E19-s3-adapter-20261211.json).
    OI_ADAPTER_S3="s3://${OI_BUCKET:?OI_BUCKET unset}/${OI_AGENT:-train}/$tag/$(basename "$ad")/" \
      $UV run --no-sync python -m oi.train.infer_fatura "$rt" "$ad" "$PRICE" \
        --split "$SPLIT" --limit "$LIMIT" --max-lora-rank "$((rank > 16 ? rank : 16))" \
      || { echo "INFER_FAILED $rt"; fail=1; }
  done
done
echo "E19_QUEUE_DONE fail=$fail"
exit $fail
