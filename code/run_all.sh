#!/bin/bash
cd "$(dirname "$0")"
JOBS=${JOBS:-2}
mkdir -p ../results/logs
for jb in "0 7" "0 5" "0 6" "0 4" "3 5" "3 4" "0 3" "0 2" "3 3" "3 2" "3 5 --mu1" "3 4 --mu1" "3 3 --mu1" "3 2 --mu1"; do
  set -- $jb
  tag="d$1_N$2${3:+_mu1}"
  python3 certify.py $jb > ../results/logs/cert_${tag}.log 2>&1 &
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 2; done
done
wait
python3 reference.py > ../results/logs/reference.log 2>&1
