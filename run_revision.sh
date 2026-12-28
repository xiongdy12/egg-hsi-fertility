#!/usr/bin/env bash
# Experiments of the first revision (8980 trainings). Finished folds are skipped, so the script can be restarted.
#   [MODE=gpu|ram] [DRY=1] bash run_revision.sh CUBES SPECTRA_CSV "GPU ids" [processes per GPU] [GPU memory limit per process, GB]
#   MODE=gpu loads the cubes (12 GB) to the GPU; MODE=ram (default) keeps them in RAM and sends batches, for shared GPUs.
#   DRY=1 only prints the commands. STAGES="rev1 rev2 rev3" selects the rounds in which the experiments were run.
set -uo pipefail
DATA="${1:?folder with the preprocessed cubes}"; CSV="${2:?spectra_reference.csv}"; GPUS=(${3:?GPU ids, e.g. "0 1 2 3"}); PP="${4:-1}"; CAP="${5:-8}"
cd "$(dirname "$0")"; mkdir -p logs
W=$(( ${#GPUS[@]} * PP )); STAGES=" ${STAGES:-rev1 rev2 rev3} "
if [ "${MODE:-ram}" = gpu ]; then RAM=""; else RAM="--ram"; export HEMAT_MEMORI=1; fi          # HEMAT_MEMORI: smaller GPU buffers
RES="${RES:-128}"; EXTRA="${EXTRA:-}"                                                          # quick test: EXTRA="--epochs 1 --max_folds 1"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" WAJIB_PRETRAINED=1   # stop if ImageNet weights are missing
trap 'echo "stopped"; kill $(jobs -p) 2>/dev/null; exit 1' TERM INT
stage(){ # log name, command
  local nm="$1"; shift; local P=() r=0 bad=0
  echo "[$(date '+%F %H:%M')] $nm: $*"
  [ -n "${DRY:-}" ] && return
  for g in "${GPUS[@]}"; do for _ in $(seq "$PP"); do
    CUDA_VISIBLE_DEVICES=$g python -u "$@" --data "$DATA" --res "$RES" $RAM --gpu_cap "$CAP" --rank $r --world $W $EXTRA > "logs/${nm}_$r.log" 2>&1 & P+=($!); r=$((r+1))
  done; done
  for p in "${P[@]}"; do wait "$p" || bad=$((bad+1)); done
  [ $bad -eq 0 ] || echo "  $bad processes failed, see logs/${nm}_*.log"
}
T=train_cube.py; A=(--anchor_csv "$CSV"); FW=(--split temporal --cut 18Dec); FWI=(--split temporal_inner --cut 18Dec)
[ -n "${DRY:-}" ] || python $T --data "$DATA" --res "$RES" --build_cache || exit 1

# round 1 (3130 trainings): controls C2 and C3, widths, nested selection of k and w, spatial tests, forward split
case "$STAGES" in *" rev1 "*) C=configs_rev1
stage rev1_forward        $T --configs $C/temporal.jsonl      --out runs_temporal       "${FW[@]}" "${A[@]}"
stage rev1_controls       $T --configs $C/lodo_1kontrol.jsonl --out runs                "${A[@]}"
stage rev1_forward_inner  $T --configs $C/temporal.jsonl      --out runs_temporal_inner "${FWI[@]}" "${A[@]}"
stage rev1_spatial_test   spatial_tests.py --seeds 3 --out results_spatial_rev1
stage rev1_spatial_train  $T --configs $C/lodo_3spasial.jsonl --out runs
stage rev1_widths         $T --configs $C/lodo_4lebar.jsonl   --out runs
stage rev1_nested         $T --configs $C/nested.jsonl        --out runs_nested         --split nested ;; esac

# round 2 (3885 trainings): control C2-L, rolling retraining, training without marked eggs, five seeds everywhere
case "$STAGES" in *" rev2 "*) C=configs_rev2
stage rev2_controls       $T --configs $C/r2_kontrol.jsonl        --out runs
stage rev2_forward        $T --configs $C/r2_temporal.jsonl       --out runs_temporal       "${FW[@]}"
stage rev2_forward_inner  $T --configs $C/r2_temporal.jsonl       --out runs_temporal_inner "${FWI[@]}"
stage rev2_rolling        $T --configs $C/r2_bergulir.jsonl       --out runs_rolling        --split rolling       --cut 18Dec "${A[@]}"
stage rev2_without_marked $T --configs $C/r2_bersih.jsonl         --out runs_clean5         --exclude flagged_eggs.csv
stage rev2_spatial_train  $T --configs $C/r2_spasial.jsonl        --out runs
stage rev2_spatial_test   spatial_tests.py --seeds 5 --out results_spatial_rev1
stage rev2_random_splits  $T --configs $C/r2_acak.jsonl           --out runs_random         --split random
stage rev2_rolling_inner  $T --configs $C/r2_bergulir_dalam.jsonl --out runs_rolling_inner  --split rolling_inner --cut 18Dec
stage rev2_backbones      $T --configs $C/r2_backbone.jsonl       --out runs
stage rev2_sensors        $T --configs $C/r2_sensor.jsonl         --out runs ;; esac

# round 3 (1965 trainings): architecture selected on inner folds
case "$STAGES" in *" rev3 "*) C=configs_rev3
stage rev3_lodo           $T --configs $C/r3_lodo.jsonl     --out runs
stage rev3_nested         $T --configs $C/r3_nested.jsonl   --out runs_nested         --split nested
stage rev3_forward        $T --configs $C/r3_temporal.jsonl --out runs_temporal       "${FW[@]}"
stage rev3_forward_inner  $T --configs $C/r3_temporal.jsonl --out runs_temporal_inner "${FWI[@]}" ;; esac
echo "[$(date '+%F %H:%M')] finished; next: python paper_statistics.py --data . --out results_paper"
