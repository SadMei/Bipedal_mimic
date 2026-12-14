#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
run_name=${1:?provide a unique run name}
case "$run_name" in *[!a-zA-Z0-9_-]*|'') exit 2 ;; esac
log_dir=../.setup/logs
mkdir -p "$log_dir"
log_file="$log_dir/$run_name.log"
status_file="$log_dir/$run_name.exit_code"
source_dir="../.setup/run_sources/$run_name"
if [[ -e "outputs/$run_name" || -e "$log_file" || -e "$source_dir" ]]; then
  echo "Refusing to overwrite an existing run: $run_name" >&2
  exit 2
fi
.venv/bin/python - "$source_dir" <<'PY'
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
destination = Path(sys.argv[1])
destination.mkdir(parents=True, exist_ok=False)
names = subprocess.check_output(['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z']).decode().split('\0')
files = [Path(name) for name in sorted(set(names)) if name and Path(name).is_file()]
hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
(destination / 'file_sha256.json').write_text(json.dumps(hashes, indent=2) + '\n')
(destination / 'git_head.txt').write_bytes(subprocess.check_output(['git', 'rev-parse', 'HEAD']))
(destination / 'working_tree.patch').write_bytes(subprocess.check_output(['git', 'diff', 'HEAD']))
# Keep executable source/config; large meshes and pre-existing weights are hashed.
with tarfile.open(destination / 'source.tar.gz', 'w:gz') as archive:
    for path in files:
        if path.stat().st_size < 5_000_000:
            archive.add(path, arcname=str(path))
PY
if [[ $? != 0 ]]; then exit 1; fi
printf 'Started %s | physics=amp_r2_calibrated | world=MLP | iterations=30000\n' "$(TZ=Asia/Shanghai date --iso-8601=seconds)" | tee "$log_file"
./run_lafan.sh train bsrl \
  --physics-profile amp_r2_calibrated --iterations 30000 --seed 0 --reference-dim 1290 \
  --world-model-type mlp --world-dims 2048 2048 2048 \
  --world-prediction state_delta --actor-input-normalization \
  --critic-input-normalization --world-model-normalization --motion-anchor-ori-b \
  --eval-interval 1000 --eval-num-envs 40 \
  --checkpoint-interval 1000 --full-checkpoint-interval 0 --log-interval 10 \
  --output "outputs/$run_name" 2>&1 | tee -a "$log_file"
training_status=${PIPESTATUS[0]}
printf '%s\n' "$training_status" > "$status_file"
if [[ "$training_status" == 0 ]]; then
  for tag in best last; do
    .venv/bin/python scripts/export_supermimic_onnx.py \
      --checkpoint "outputs/$run_name/policy_$tag.pt" \
      --output "outputs/$run_name/exported/policy_$tag.onnx" >> "$log_file" 2>&1
    printf '%s\n' "$?" > "$log_dir/$run_name.export_$tag.exit_code"
  done
fi
printf 'Finished %s | training_exit_code=%s\n' "$(TZ=Asia/Shanghai date --iso-8601=seconds)" "$training_status" | tee -a "$log_file"
exit "$training_status"
