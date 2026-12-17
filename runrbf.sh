#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
dataset=${1:?Usage: ./runrbf.sh dataset [classification|regression]}
case "$dataset" in *[!a-zA-Z0-9_.-]*) exit 2;; esac
DATA=${DATA:-$HOME/Desktop/ERGASIES/FeatureConstruction2/datasets/tenfolding}
case "$dataset" in housing|concrete|abalone|airfoil|friedman) task=regression;; ionosphere|wine|dermatology|texture|cleveland) task=classification;; *) task=${2:-${TASK:-}};; esac
task=${2:-$task}
[[ $task == classification || $task == regression ]] || { echo 'Specify classification or regression as second argument'; exit 2; }
folds=${FOLDS:-10}; runs=${RUNS:-10}; hidden=${HIDDEN:-10}; budget=${BUDGET:-3000}
methods=${METHODS:-standard,l2,width_reg,dsp_rbf,dsp_soft,dsp_dual_l2,dsp_soft_l2,dsp_soft_diversity_l2}
for ((i=1;i<=folds;i++)); do for ext in train test; do [[ -r "$DATA/${dataset}_${i}.$ext" ]] || { echo "Missing $DATA/${dataset}_${i}.$ext"; exit 1; }; done; done
[[ -x ./saturation_rbf ]] || make
out=${OUTPUT:-results_rbf}; mkdir -p "$out/$dataset"
exec 9>"$out/$dataset/.lock"; flock -n 9 || { echo 'Dataset already running'; exit 1; }
tune=(); [[ ${TUNE:-yes} != yes ]] || tune=(--tune)
config="$task|$DATA|$folds|$runs|$hidden|$budget|$methods|${TUNE:-yes}|${GAMMA:-0.01}"
manifest="$out/$dataset/config.txt"
if [[ -f $manifest && $(cat "$manifest") != "$config" ]]; then echo 'Configuration changed: use a different OUTPUT directory'; exit 1; fi
printf '%s\n' "$config" > "$manifest"
pids=(); trap 'for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done; exit 130' INT TERM
for norm in no yes; do
 python3 -u run_experiments.py "$dataset" --data-dir "$DATA" --task "$task" --folds "$folds" --runs "$runs" --hidden "$hidden" --budget "$budget" --normalize "$norm" --width local --loss mse --output "$out" --methods "$methods" --diversity-gamma "${GAMMA:-0.01}" "${tune[@]}" > "$out/$dataset/$norm.log" 2>&1 &
 pids+=("$!")
done
status=0; for p in "${pids[@]}"; do wait "$p" || status=1; done
exit "$status"
