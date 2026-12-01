#!/usr/bin/env bash
# Eksperimen revisi: (1) rekalibrasi uji temporal [CPU], (2) pembanding transformer [GPU].
# Pemakaian (dari ~/egg_hsi, venv aktif):
#   nohup bash run_revisi.sh /raid/home/tegar/egg_hsi/cubes /raid/home/tegar/egg_hsi/raw/spectra_reference.csv 7 > revisi.log 2>&1 &
set -euo pipefail
DATA="${1:?folder cubes}"; CSV="${2:?spectra_reference.csv}"; GPU="${3:-7}"
cd "$(dirname "$0")"; mkdir -p logs

echo "[$(date +%H:%M)] 1/4 Rekalibrasi temporal (CPU, berjalan di latar)"
python -u recalib.py --runs_temporal runs_temporal --csv "$CSV" --out results_recalib > logs/recalib.log 2>&1 &
PID_RC=$!

echo "[$(date +%H:%M)] 2/4 Transformer (Swin-T, SSFTT) di GPU $GPU"
python train_cube.py --make_configs_tf configs_tf.jsonl
CUDA_VISIBLE_DEVICES=$GPU python -u train_cube.py --data "$DATA" --configs configs_tf.jsonl --out runs \
  --res 128 > logs/tf_rank0.log 2>&1

echo "[$(date +%H:%M)] 3/4 Latensi transformer"
CUDA_VISIBLE_DEVICES=$GPU taskset -c 0-3 python benchmark_latency.py --configs configs_tf.jsonl \
  --res 128 --out results_latency_tf --gpu > logs/latency_tf.log 2>&1

echo "[$(date +%H:%M)] 4/4 Ringkasan"
python tf_analysis.py runs results_tf
wait $PID_RC
echo "[$(date +%H:%M)] SELESAI -> results_recalib/summary.md, results_tf/summary.md, results_latency_tf/summary.md"
