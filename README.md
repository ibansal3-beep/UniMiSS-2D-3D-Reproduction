# UniMiSS+ 2D and 3D Reproduction

## Overview

This repository documents the reproduction and evaluation
of UniMiSS+ for two downstream medical image classification
benchmarks:

- ChestXR: 2D chest radiograph classification
- RICORD: 3D chest CT classification

The experiments were conducted using officially released
UniMiSS+ pretrained weights and downstream fine-tuning code.

## Author

Ishita Bansal
Arizona State University
CSE 494 | Fall 2026 | Practice 3

## Original Research

UniMiSS+: Universal Medical Self-Supervised Learning
From Cross-Dimensional Unpaired Data.

Xie et al., IEEE TPAMI, 2024.

- Paper: https://doi.org/10.1109/TPAMI.2024.3436105
- Official code: https://github.com/YtongXie/UniMiSS-code
- Base commit: `68be0a4d30f3649df00fbf31a593cba26b1bbe68`

## Dataset Distribution

| Dataset | Training | Validation | Testing |
|---|---:|---:|---:|
| ChestXR (2D) | 17,958 | Not separately reported | 3,432 |
| RICORD (3D) | 194 | 52 | 84 |

All dataset manifest record counts were verified.

Raw medical images, dataset manifests and model
checkpoints are not distributed in this repository.

## Computing Environment

- Platform: ASU Sol
- GPU: NVIDIA A100
- Python: 3.9.23
- PyTorch: 2.1.2+cu121
- Torchvision: 0.16.2+cu121
- NumPy: 1.26.4
- Batchgenerators: 0.25.1
- SimpleITK: 2.5.7
- NiBabel: 5.3.3
- PyDICOM: 2.4.4

The installed Python packages are recorded in
`requirements.txt`.

## Experimental Configuration

| Parameter | ChestXR | RICORD |
|---|---|---|
| Architecture | MiTPlus_encoder | MiT+ 3D |
| Classes | 3 | 2 |
| Input size | 224 x 224 | 64 x 128 x 128 |
| Batch size | 32 | 8 |
| Learning rate | 1e-4 | 1e-5 |
| Optimizer | AdamW | AdamW |
| Configured epochs | 30 | 200 |
| Completed epochs | 30 | 50 |
| Random seed | 1234 | Not verified |

## Results

| Metric | ChestXR (2D) | RICORD (3D) |
|---|---:|---:|
| Accuracy (%) | 94.9000 | 85.7143 |
| ROC AUC (%) | 99.3705 | 90.5203 |
| Average Precision (%) | 98.6296 | 96.2355 |
| Published ROC AUC (%) | 99.3900 | 89.9200 |
| AUC Difference (pp) | -0.0195 | +0.6003 |

The published ChestXR and RICORD results correspond
to Tables III and II, respectively, using 100% labels.

The comparison is descriptive and does not establish
strict replication or statistical superiority.

## Training Results

### ChestXR Training Loss

![ChestXR Training Loss](results/figures/01_ChestXR_Training_Loss.png)

### RICORD Training Loss

![RICORD Training Loss](results/figures/02_RICORD_Training_Loss.png)

### RICORD Validation AUC

![RICORD Validation AUC](results/figures/03_RICORD_Validation_AUC.png)

### RICORD Validation Accuracy

![RICORD Validation Accuracy](results/figures/04_RICORD_Validation_Accuracy.png)

## Benchmark Comparison

![Benchmark Comparison](results/figures/05_UniMiSS_Benchmark_Comparison.png)

## Final Test Performance

![Final Test Performance](results/figures/06_Final_Test_Performance.png)

## Implementation Modifications

### 2D Classification

Replaced deprecated NumPy np.int calls with Python int
in the training and testing dataset loaders.

### 3D Classification

Updated the Compose import for compatibility with
batchgenerators 0.25.1.

Added scripts for:

- DICOM geometry validation
- DICOM-to-NIfTI conversion
- SLURM job submission
- Training continuation

## Technical Challenges

### RICORD Dataset Conversion

The initial conversion produced 329 out of 330 volumes.

One CT series contained an inconsistent slice.
Geometry-aware reconstruction using the remaining
134 consistent slices restored dataset completeness.

The effect of excluding this slice on model predictions
was not independently measured.

### Training Continuation

The 3D experiment was completed in three stages:

- Epochs 0-26
- Epochs 27-29
- Epochs 30-49

Model weights were restored between stages, but the
AdamW optimizer state was reinitialized.

### Checkpoint Selection

The 3D checkpoint was selected using validation ROC AUC.

- Best epoch: 23 (zero-indexed)
- Best validation ROC AUC: 85.6072%
- Held-out test ROC AUC: 90.5203%

## Repository Structure

    UniMiSSPlus/
      Downstream/
        2D/Cls/
        3D/RICORD/
    configs/
    docs/
    licenses/
    results/
      ChestXR/
      RICORD/
      benchmark/
      figures/
    scripts/
    requirements.txt
    LICENSE
    README.md

## Reproducibility Limitations

- Dataset splits and published evaluation protocols
  may differ.
- Patient-level independence has not been verified.
- Only one experimental run per task is reported.
- Repeated-seed experiments and confidence intervals
  are not available.
- The 3D training continuation did not restore
  optimizer state.
- Some scripts contain machine-specific paths.
- Installation and execution in an independent
  environment have not yet been validated.

## License

Original UniMiSS code is distributed under its
original MIT License, preserved in
`licenses/UniMiSS-LICENSE`.

Original contributions are covered by the
repository MIT License, subject to applicable
third-party restrictions.

## Disclaimer

This repository is intended for academic research
and educational purposes. The models have not
been clinically validated.

## Additional Documentation

- [Reproducibility Guide](docs/reproducibility.md)
- [Source Code Provenance](docs/source_provenance.md)
- [Path Configuration](docs/path_configuration.md)
- [Computing Environment](configs/environment.txt)
- [Dataset Counts](configs/dataset_counts.csv)
