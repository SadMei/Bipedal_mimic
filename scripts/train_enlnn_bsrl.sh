#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
run_name=${1:?provide a unique run name}
case "$run_name" in *[!a-zA-Z0-9_-]*|'') exit 2 ;; esac
log_dir=../.setup/logs
mkdir -p "$log_dir"
log_file="$log_dir/$run_name.log"
status_file="$log_dir/$run_name.exit_code"
if [[ -e "outputs/$run_name" || -e "$log_file" ]]; then
  echo "Refusing to overwrite an existing run: $run_name" >&2
  exit 2
fi
printf 'Started %s | EnLNN-GRU | parameters=8612197 | iterations=30000\n' "$(date --iso-8601=seconds)" | tee "$log_file"
./run_lafan.sh train bsrl \
  --iterations 30000 --seed 0 --reference-dim 1290 \
  --world-prediction state_delta --actor-input-normalization \
  --critic-input-normalization --world-model-normalization --motion-anchor-ori-b \
  --world-model-type enlnn_gru --world-history-length 32 \
  --world-gru-hidden-size 960 --world-gru-layers 2 --world-dims 84 403 \
  --enlnn-energy-weight 0.2 --enlnn-residual-weight 0.0001 \
  --enlnn-anchor-weight 0.0001 \
  --eval-interval 1000 --eval-num-envs 40 \
  --checkpoint-interval 1000 --full-checkpoint-interval 0 --log-interval 10 \
  --output "outputs/$run_name" 2>&1 | tee -a "$log_file"
training_status=${PIPESTATUS[0]}
printf '%s\n' "$training_status" > "$status_file"
printf 'Finished %s | exit_code=%s\n' "$(date --iso-8601=seconds)" "$training_status" | tee -a "$log_file"
exit "$training_status"
