#!/bin/bash
# usage: scripts/pretrain_then_cl.sh <tag> <epochs> [extra pretrain args...]
cd "$(dirname "$0")/.."
TAG=$1; EP=$2; shift 2
CK=pretrained/SDM_1K_k10_ImageNet32_s0_${TAG}.ckpt
.venv/bin/python pretrain.py --seed 0 --epochs $EP --out $CK "$@" > pretrained/pretrain_s0_${TAG}.log 2>&1 || { echo PRETRAIN FAILED; tail -20 pretrained/pretrain_s0_${TAG}.log; exit 1; }
tail -2 pretrained/pretrain_s0_${TAG}.log
scripts/short_cl.sh $CK short200_pre${TAG}_s0
