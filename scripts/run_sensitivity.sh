#!/bin/bash
# lambda sensitivity: one-at-a-time, A0 and A1 bases, seeds 0-2, resumable (finished outputs are skipped)
P=$HOME/patchtrust; S=$P/sens; PY=$P/env/bin/python
mkdir -p $S/runs $S/eval $S/logs
cd $P/code
export OMP_NUM_THREADS=2
job() { # name base seed lam1 lam2 gpu
  local n=$1 b=$2 s=$3 l1=$4 l2=$5 g=$6
  if [ ! -e $S/runs/$n/train_summary.json ]; then
    CUDA_VISIBLE_DEVICES=$g $PY -m patchtrust.train --data $P/data/CamVid --out $S/runs/$n --mode heads --base $P/runs/${b}_s$s/best.pt \
      --gate learned --lam1 $l1 --lam2 $l2 --epochs 80 --lr 1e-3 --eval_every 4 --patience 24 --seed $s --workers 5 > $S/logs/$n.log 2>&1
  fi
  if [ ! -e $S/eval/$n.json ]; then
    CUDA_VISIBLE_DEVICES=$g $PY -m patchtrust.evaluate --data $P/data/CamVid --kitti /nonexistent --ckpt $S/runs/$n/best.pt \
      --base $P/runs/${b}_s$s/best.pt --ref $P/runs/A0_s$s/best.pt --out $S/eval/$n > $S/logs/ev_$n.log 2>&1
  fi
  echo "done $n $?" >> $S/done.txt
}
G=(0 2); i=0
for s in 0 1 2; do for b in A1 A0; do
 for c in "0.05 0.1 l1lo" "0.8 0.1 l1hi" "0.2 0.025 l2lo" "0.2 0.4 l2hi"; do
  set -- $c
  job ${b}_A5${3}_s$s $b $s $1 $2 ${G[$((i%2))]} &
  i=$((i+1))
  while [ $(jobs -rp | wc -l) -ge 6 ]; do sleep 5; done
 done
done; done
wait
echo ALLDONE >> $S/done.txt
