#!/bin/bash
# GPU worker v2: like worker.sh, plus a per-GPU stop.
# Usage: nohup bash jobs/worker2.sh <gpu_id> >> logs/worker_gpu<id>.log 2>&1 &
# Stops when jobs/STOP or jobs/STOP_gpu<id> exists. If STOP_gpu<id> appears while a job runs and that job is killed
# (jobs/switch_gpu.sh does this), the job goes back to pending/ instead of failed/, so another GPU reruns it.
# The job runs in its own process group (setsid); its pgid is written to running/<job>.pgid, its GPU to running/<job>.gpu.
GPU=$1
J=/workspace/S115065538/pruning_reproduction/jobs
mkdir -p $J/pending $J/running $J/done $J/failed
export HF_HOME=/workspace/models
stopped() { [ -e $J/STOP ] || [ -e $J/STOP_gpu$GPU ]; }
while ! stopped; do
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
  echo $GPU > $J/running/${job%.sh}.gpu
  CUDA_VISIBLE_DEVICES=$GPU setsid bash $J/running/$job > /workspace/S115065538/pruning_reproduction/logs/job_${job%.sh}.log 2>&1 &
  pid=$!
  echo $pid > $J/running/${job%.sh}.pgid
  wait $pid
  rc=$?
  rm -f $J/running/${job%.sh}.pgid $J/running/${job%.sh}.gpu
  if [ $rc -eq 0 ]; then mv $J/running/$job $J/done/
  elif [ -e $J/STOP_gpu$GPU ]; then mv $J/running/$job $J/pending/; rc="$rc (killed by GPU switch, requeued)"
  else mv $J/running/$job $J/failed/; fi
  echo "[$(date '+%F %T')] GPU$GPU end $job rc=$rc"
done
echo "[$(date '+%F %T')] GPU$GPU worker stopped"
