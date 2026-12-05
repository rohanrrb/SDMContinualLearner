#!/bin/bash
# Vehicles-last task order (bird/cat, deer/dog, frog/horse, airplane/automobile, ship/truck),
# short CL (200 epochs/task): full vs no-vehicle 50-epoch pre-training (the section 2 pair), seed 0, in parallel.
# usage: scripts/vehlast_cl.sh
cd "$(dirname "$0")/.."
pids=()
for TAG in ep50 ep50_noveh; do
  ID=short200_pre${TAG}_vehlast_s0
  .venv/bin/python run_logged.py --seed 0 --load_path pretrained/SDM_1K_k10_ImageNet32_s0_${TAG}.ckpt \
      --epochs_per_task 200 --split_subdir CIFAR10_VehLast --run_id $ID > runs/$ID.log 2>&1 & pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
for f in runs/short200_pre*_vehlast_s0.log; do echo "$f $(grep -o 'WALL.*' $f)"; done
exit $rc
