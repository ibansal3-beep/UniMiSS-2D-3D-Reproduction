# Path Configuration

The original experiments were conducted on ASU Sol.

## Original workspace

/scratch/ibansal3/UniMiSSPlus/

## Workspace structure

- env/: Python environment
- repository/: Original UniMiSS source code
- runs/: Training checkpoints and experimental results

## Scripts requiring path configuration

1. train_resume.py
2. train_resume_50.py
3. convert_ricord.sbatch
4. generate_figures.py
5. generate_figures_v2.py
6. fix_figure2.py

These scripts contain absolute paths corresponding
to the original experimental environment.

Users reproducing these experiments must adjust
the paths to match their local workspace.

Original scripts are preserved for experimental
provenance.

Portable execution has not yet been validated.
