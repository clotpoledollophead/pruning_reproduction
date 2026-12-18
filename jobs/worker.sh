#!/bin/bash
# GPU worker: repeatedly claims the oldest job script from jobs/pending/ and runs it on one GPU.
# Usage: nohup bash jobs/worker.sh <gpu_id> > logs/worker_gpu<id>.log 2>&1 &
# Stops when jobs/STOP exists. Idles (polls every 60s) when the queue is empty.
GPU=$1
J=/workspace/S115065538/pruning_reproduction/jobs
mkdir -p $J/pending $J/running $J/done $J/failed
export HF_HOME=/workspace/models
while [ ! -e $J/STOP ]; do
  job=""
  exec 9>$J/.lock
  flock 9
  for f in $(ls $J/pending/*.sh 2>/dev/null | sort); do
    name=$(basename $f)
    mv $f $J/running/$name && job=$name && break
  done
  flock -u 9
  if [ -z "$job" ]; then sleep 60; continue; fi
  echo "[$(date '+%F %T')] GPU$GPU start $job"
  CUDA_VISIBLE_DEVICES=$GPU bash $J/running/$job > /workspace/S115065538/pruning_reproduction/logs/job_${job%.sh}.log 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then mv $J/running/$job $J/done/; else mv $J/running/$job $J/failed/; fi
  echo "[$(date '+%F %T')] GPU$GPU end $job rc=$rc"
done
