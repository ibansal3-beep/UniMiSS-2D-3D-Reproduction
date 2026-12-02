# Reproducibility Guide

## 1. Repository Setup

Clone the reproduction repository:

    git clone git@github.com:ibansal3-beep/UniMiSS-2D-3D-Reproduction.git
    cd UniMiSS-2D-3D-Reproduction

Access permission is required if the repository is private.

## 2. Python Environment

The original experiments used:

- Python 3.9.23
- PyTorch 2.1.2
- Torchvision 0.16.2
- CUDA 12.1 PyTorch build
- NVIDIA A100 GPU

Suggested environment setup:

    conda create -n unimiss python=3.9.23 -y
    conda activate unimiss

Install the CUDA-specific PyTorch packages:

    pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121

Install the remaining recorded dependencies:

    pip install -r requirements.txt

The requirements file records the original installed
packages. Independent installation has not been tested.

## 3. Original UniMiSS+ Implementation

Official repository:

https://github.com/YtongXie/UniMiSS-code

Base commit:

68be0a4d30f3649df00fbf31a593cba26b1bbe68

Obtain the official pretrained UniMiSS+ checkpoint
using the instructions in the original repository.

Pretrained weights are not included here.

## 4. Dataset Preparation

### ChestXR

Obtain the original CXR COVID-19 dataset using
the official dataset access instructions.

Retrieve the required dataset manifests from
the original UniMiSS repository at the recorded commit.

Expected sample counts:

- Training: 17958
- Testing: 3432

### RICORD

Obtain MIDRC-RICORD-1A and MIDRC-RICORD-1B
through their authorized distribution channels.

Expected sample counts:

- Training: 194
- Validation: 52
- Testing: 84

The original experiments used NIfTI volumes
reconstructed from DICOM series.

Custom preprocessing scripts are located in:

    UniMiSSPlus/Downstream/3D/RICORD/scripts/

Review dataset permissions and adjust local paths
before executing these scripts.

## 5. ChestXR Fine-Tuning

Source directory:

    UniMiSSPlus/Downstream/2D/Cls/

Training entry point:

    main.py

Original configuration:

- Epochs: 30
- Batch size: 32
- Learning rate: 0.0001
- Optimizer: AdamW
- Input dimensions: 224 x 224
- Seed: 1234
- Number of classes: 3

See the original downstream README and saved
experimental configuration for additional details.

## 6. RICORD Fine-Tuning

Source directory:

    UniMiSSPlus/Downstream/3D/RICORD/

Training entry points:

- train.py
- train_resume.py
- train_resume_50.py

Original configuration:

- Configured epochs: 200
- Completed epochs: 50
- Batch size: 8
- Learning rate: 0.00001
- Optimizer: AdamW
- Input dimensions: 64 x 128 x 128
- Number of classes: 2

Training was completed in three stages:

1. Epochs 0-26
2. Epochs 27-29
3. Epochs 30-49

Model weights were restored between stages.
Optimizer state was not restored.

## 7. Evaluation

RICORD evaluation entry point:

    test.py

Checkpoint selection was based on validation ROC AUC.

Best validation epoch: 23 (zero-indexed).

Evaluation records are available in:

    results/ChestXR/
    results/RICORD/
    results/benchmark/

## 8. Figure Generation

The original plotting scripts are available in:

    scripts/

Generated PNG and PDF figures are available in:

    results/figures/

The plotting scripts require access to the original
run-directory structure and may require path adjustments.

## 9. Expected Results

ChestXR:

- ROC AUC: 99.3705%
- Accuracy: 94.9000%
- Average precision: 98.6296%

RICORD:

- ROC AUC: 90.5203%
- Accuracy: 85.7143%
- Average precision: 96.2355%

These are recorded experimental results,
not guaranteed outcomes of independent reruns.

## 10. Reproducibility Limitations

- Machine-specific paths require configuration.
- Patient-level independence has not been verified.
- Dataset splits and evaluation protocols may differ
  from the published benchmarks.
- Only one experimental run per task is reported.
- Optimizer state was reset during 3D continuation.
- Independent execution has not been validated.
- Raw datasets and model checkpoints are excluded.

This repository documents the completed experiments
and is not a validated one-command reproduction pipeline.
