#!/bin/bash
#SBATCH -A m5242_g
#SBATCH -q gpu_regular
#SBATCH -C gpu
#SBATCH --nodes 1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --time 01:30:00
#SBATCH -o /pscratch/sd/t/tbalasoo/2026/CLMM/SDMContinualLearner/runs/fourmeth_ord_b.log

/pscratch/sd/t/tbalasoo/2026/CLMM/SDMContinualLearner/scripts/stageC_launch_ordinal.sh \
  scripts/_fm_ord_01.txt
