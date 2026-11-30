#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
data_dir=data/processed_sec4_item2
out_dir=outputs/test_item2

uv run --locked evaluate.py \
  --data-dir "$data_dir" --split test --tie-break positive-last \
  --out-dir "$out_dir/mostpop"

# Epoch 5 was selected on validation in the original ID-only experiment.
uv run --locked python -u linda_exp_setting/train_lightfm_three.py \
  --data-dir "$data_dir" --variant id_only \
  --no-components 64 --threads 1 --seed 42 --learning-rate 0.05 \
  --max-epochs 5 --eval-every 5 --evaluate-test \
  --tag item2_id_only_dim64_lr0.05 --out-dir "$out_dir/lightfm"

uv run --locked python -u linda_exp_setting/train_lightfm_three.py \
  --data-dir "$data_dir" --variant tags --group-alpha 1 \
  --no-components 64 --threads 1 --seed 42 --learning-rate 0.025 \
  --max-epochs 35 --eval-every 5 --patience 8 \
  --popularity-weight 0.25 --select-on-blend --evaluate-test \
  --tag item2_tags_dim64_lr0.025_pop0.25 --out-dir "$out_dir/lightfm"
