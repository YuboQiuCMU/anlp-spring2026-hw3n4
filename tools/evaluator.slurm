#!/bin/bash
#SBATCH --job-name=evaluate
#SBATCH -A cis250187p
#SBATCH -p GPU-shared
#SBATCH --gres=gpu:v100-32:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=3:00:00
#SBATCH --output=logs/evaluate_%j.out
#SBATCH --error=logs/evaluate_%j.err

mkdir -p logs

module load anaconda3
conda activate /ocean/projects/cis250187p/yqiu11/conda_envs/emotion

python /ocean/projects/cis250187p/yqiu11/A3.2/tools/evaluator.py