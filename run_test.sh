#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
case "${1:-leave-one-out}" in
  leave-one-out)
    data_dir=data/processed_sec4_item2
    out_dir=outputs/test_item2
    tag_prefix=item2
    ;;
  temporal)
    data_dir=data/processed_temporal_item2
    out_dir=outputs/temporal_item2_test
    tag_prefix=temporal_item2
    ;;
  *)
    echo "Usage: bash run_test.sh [leave-one-out|temporal] [seed]" >&2
    exit 2
    ;;
esac

seed="${2:-42}"
if [[ ! "$seed" =~ ^[0-9]+$ ]]; then
  echo "The model seed must be a nonnegative integer" >&2
  exit 2
fi
if [[ "$seed" == 42 || ! -s "$out_dir/mostpop/metrics.json" || ! -s "$out_dir/mostpop/ranks.csv" ]]; then
  uv run --locked evaluate.py \
    --data-dir "$data_dir" --split test --tie-break positive-last \
    --out-dir "$out_dir/mostpop"
fi
model_out="$out_dir/lightfm"
if [[ "$seed" != 42 ]]; then
  model_out="$out_dir/seed$seed/lightfm"
fi

# Epoch 5 was selected on the corresponding ID-only validation split.
uv run --locked python -u linda_exp_setting/train_lightfm_three.py \
  --data-dir "$data_dir" --variant id_only \
  --no-components 64 --threads 1 --seed "$seed" --learning-rate 0.05 \
  --max-epochs 5 --eval-every 5 --evaluate-test \
  --tag "${tag_prefix}_id_only_dim64_lr0.05" --out-dir "$model_out"

uv run --locked python -u linda_exp_setting/train_lightfm_three.py \
  --data-dir "$data_dir" --variant tags --group-alpha 1 \
  --no-components 64 --threads 1 --seed "$seed" --learning-rate 0.025 \
  --max-epochs 35 --eval-every 5 --patience 8 \
  --popularity-weight 0.25 --select-on-blend --evaluate-test \
  --tag "${tag_prefix}_tags_dim64_lr0.025_pop0.25" --out-dir "$model_out"
