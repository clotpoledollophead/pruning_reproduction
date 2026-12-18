#!/bin/bash
# Move the job queue to other GPUs at a given time.
# Usage: nohup bash jobs/switch_gpu.sh "<date>" "<old gpus>" "<new gpus>" > logs/switch_gpu.log 2>&1 &
#   e.g. switch_gpu.sh "2026-12-18 00:00" "0 1" "3"
# At <date>: stop the workers on the old GPUs (STOP_gpu<id>), kill the jobs running there (they are requeued to
# pending/ by worker2.sh and rerun from the start), and start worker2.sh on each new GPU.
J=/workspace/S115065538/pruning_reproduction/jobs
L=/workspace/S115065538/pruning_reproduction/logs
AT=$(date -d "$1" +%s); OLD=$2; NEW=$3
echo "[$(date '+%F %T')] waiting until $1 to move queue from GPU [$OLD] to GPU [$NEW]"
while [ $(date +%s) -lt $AT ]; do sleep 30; done
for g in $OLD; do touch $J/STOP_gpu$g; done
for f in $J/running/*.gpu; do
  [ -e "$f" ] || continue
  g=$(cat $f); job=$(basename $f .gpu)
  for o in $OLD; do
    if [ "$g" = "$o" ] && [ -e $J/running/$job.pgid ]; then
      echo "[$(date '+%F %T')] killing $job on GPU$g (requeue)"
      kill -TERM -- -$(cat $J/running/$job.pgid)
    fi
  done
done
sleep 60
for f in $J/running/*.pgid; do  # anything still alive on an old GPU: SIGKILL
  [ -e "$f" ] || continue
  job=$(basename $f .pgid); g=$(cat $J/running/$job.gpu 2>/dev/null)
  for o in $OLD; do [ "$g" = "$o" ] && kill -KILL -- -$(cat $f) 2>/dev/null; done
done
cd /workspace/S115065538/pruning_reproduction
for g in $NEW; do
  rm -f $J/STOP_gpu$g
  nohup bash jobs/worker2.sh $g >> $L/worker_gpu$g.log 2>&1 &
  echo "[$(date '+%F %T')] started worker on GPU$g (pid $!)"
done
