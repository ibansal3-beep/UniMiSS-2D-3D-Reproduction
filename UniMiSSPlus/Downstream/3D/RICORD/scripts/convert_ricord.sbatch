#!/bin/bash
#SBATCH --job-name=ricord_convert
#SBATCH --account=class_cse49478170fall2026
#SBATCH --qos=class
#SBATCH --partition=public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/ibansal3/UniMiSSPlus/ricord_convert_%j.out
#SBATCH --error=/scratch/ibansal3/UniMiSSPlus/ricord_convert_%j.err

set -euo pipefail

export OMP_NUM_THREADS=4
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=4

cd /scratch/ibansal3/UniMiSSPlus/repository/UniMiSSPlus/Downstream/2D/Cls

/scratch/ibansal3/UniMiSSPlus/env/bin/python \
    ../../3D/RICORD/scripts/convert_ricord.py
