#!/usr/bin/env bash
# e21_queue.sh — E21 job queue for ONE g6e.2xlarge host (1x L40S): optionally the raw 3-shot dev pass of one base, then
# per stack config: train (resumable) -> dev inference of its final adapter.
# prereg/E21-fatura2-base-swap.yaml (frozen on main 38c5894); hosts: wave 1 = one host per base running
#   E21_RAW=<base> scripts/e21_queue.sh configs/e21_<base>_stack_s42.yaml
# wave 2 = B s43 and B s44 on one host each; granite s43 -> s44 and olmo s43 -> s44 serially on one host each.
# Modelled on scripts/e19_queue.sh and an earlier host queue script. Why idempotent: oi-aws.sh run re-runs this script
# after a failure (5 tries); a finished adapter is not retrained (sft.py also resumes from its latest checkpoint) and a
# pass whose infer.json exists is skipped. Why the .done marker: the laptop pull declares a config pulled only after it.
# S3: sft.py syncs every checkpoint to s3://$OI_BUCKET/$OI_AGENT/<run_tag>/ and the S3 sidecar (tmux <TAG>-s3) copies
# the newest complete checkpoint too. `oi-aws.sh run` exports OI_AGENT but not OI_BUCKET, so it is read from the host's
# /etc/oi/s3.env (user-data); the queue refuses to start without it (no silent no-S3 run).
# No flash-linear-attention check: that is Qwen3.5's (A's) need; E21 trains Gemma 4, Granite 4.2 and OLMo 3 only.
# The test pass never runs from here (oi-aws.sh run --test + oi.e21.infer_x --split test after the guard).
# Env: E21_PRICE (USD/h, default g6e.2xlarge 2.242, AWS price list), E21_RAW (b|granite|olmo: run the raw pass
#      first), E21_LIMIT (0 = all docs; smoke only), OI_DATA_DIR (set by oi-aws.sh run).
# Usage (host, ~/oi/code): [E21_RAW=<base>] scripts/e21_queue.sh configs/e21_<base>_stack_s<seed>.yaml [...]
set -uo pipefail
PRICE=${E21_PRICE:-2.242}
LIMIT=${E21_LIMIT:-0}
RAW=${E21_RAW:-}
UV=${UV:-$HOME/.local/bin/uv}
CKPT=${OI_CKPT_DIR:-$HOME/oi/ckpt}
if [[ -z "${OI_BUCKET:-}" && -f /etc/oi/s3.env ]]; then set -a; . /etc/oi/s3.env; set +a; fi
[[ -n "${OI_BUCKET:-}" ]] || { echo "refusing: OI_BUCKET unset and no /etc/oi/s3.env (checkpoints would not reach S3)"; exit 1; }
export OI_BUCKET OI_AGENT=${OI_AGENT:-loop}
base_of() {  # config -> E21 base key (b|granite|olmo); refuses anything else
  case "$(grep '^base_model:' "$1" | awk '{print $2}')" in
    google/gemma-4-12B-it) echo b ;;
    ibm-granite/granite-4.2-8b) echo granite ;;
    allenai/Olmo-3-7B-Instruct) echo olmo ;;
    *) return 1 ;;
  esac
}
for cfg in "$@"; do  # all refusals before any GPU work
  [[ -f "$cfg" ]] || { echo "refusing: no config $cfg"; exit 1; }
  [[ "$(basename "$cfg")" == e21_*_stack_s4[234].yaml ]] || { echo "refusing: $cfg is not an E21 stack config"; exit 1; }
  base_of "$cfg" >/dev/null || { echo "refusing: $cfg names a base outside E21"; exit 1; }
done
[[ -z "$RAW" || "$RAW" =~ ^(b|granite|olmo)$ ]] || { echo "refusing: E21_RAW=$RAW is not an E21 base"; exit 1; }
echo "env: $($UV pip list 2>/dev/null | grep -iE '^(torch|transformers|peft|vllm|bitsandbytes) ' | tr -s ' ' | paste -sd ';' -)"
fail=0
if [[ -n "$RAW" ]]; then
  rt="e21-$RAW-raw-3shot-dev"
  if [[ -f runs/outputs/$rt/infer.json ]]; then echo "skip $rt (done)"; else
    echo "== raw $rt ($(date -u +%FT%TZ))"
    $UV run --no-sync python -m oi.e21.raw_3shot "$rt" "$RAW" "$PRICE" --limit "$LIMIT" || { echo "RAW_FAILED $rt"; fail=1; }
  fi
  [[ $fail == 0 ]] && touch "runs/outputs/$rt/.done"
fi
for cfg in "$@"; do
  tag=$(grep '^run_tag:' "$cfg" | awk '{print $2}')
  rank=$(grep '^lora_r:' "$cfg" | awk '{print $2}')
  base=$(base_of "$cfg")
  if [[ ! -f $CKPT/$tag/adapter/adapter_config.json ]]; then
    echo "== train $tag ($(date -u +%FT%TZ))"
    $UV run --no-sync python -m oi.train.sft "$cfg" || { echo "TRAIN_FAILED $tag"; fail=1; continue; }
  fi
  mkdir -p "runs/outputs/$tag-train"
  cp -n "$CKPT/$tag/train_summary.json" "runs/outputs/$tag-train/" 2>/dev/null || true
  rt="$tag-dev"
  if [[ -f runs/outputs/$rt/infer.json ]]; then echo "skip $rt (done)"; else
    echo "== infer $rt ($(date -u +%FT%TZ))"
    OI_ADAPTER_S3="s3://$OI_BUCKET/$OI_AGENT/$tag/adapter/" \
      $UV run --no-sync python -m oi.e21.infer_x "$rt" "$CKPT/$tag/adapter" "$base" "$PRICE" \
        --limit "$LIMIT" --max-lora-rank "$((rank > 16 ? rank : 16))" \
      || { echo "INFER_FAILED $rt"; fail=1; continue; }
  fi
  touch "runs/outputs/$tag-train/.done"
  echo "== done $tag ($(date -u +%FT%TZ))"
done
echo "E21_QUEUE_DONE fail=$fail"
exit $fail
