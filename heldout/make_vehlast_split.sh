#!/bin/bash
# Build the vehicles-last task order from the ordinal split:
#   task 0 bird/cat, 1 deer/dog, 2 frog/horse, 3 airplane/automobile, 4 ship/truck
# -> data/splits/ConvMixerEmbeddings/CIFAR10_VehLast/ (used by run_logged.py --split_subdir CIFAR10_VehLast)
cd "$(dirname "$0")/.."
S=data/splits/ConvMixerEmbeddings; mkdir -p $S/CIFAR10_VehLast; i=0
for src in 1 2 3 0 4; do for s in train test; do cp $S/CIFAR10/split_${s}_${src}.pt $S/CIFAR10_VehLast/split_${s}_${i}.pt; done; i=$((i+1)); done
