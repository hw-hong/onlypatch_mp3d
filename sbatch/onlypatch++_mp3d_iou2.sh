#!/usr/bin/bash

#SBATCH -J onlypatch++_mp3d
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_grad
#SBATCH -w ariel-g1
#SBATCH -t 2-0
#SBATCH -o logs/slurm-%A_onlypatch++_mp3d_iou2.out

bash
conda activate mono
cd /nas2/data/heewon.hong/onlypatch++_mp3d_v2
bash train.sh configs/monodetr_iou2.yaml

exit 0
