# Rotation/flip training augmentation

Does augmenting the training images with rotations and flips change how the classifier, L2D and Chow's rule hold up under stain shift?

This folder is self-contained. It imports code from `src/` and `scripts/` and reads the main pipeline's data, but writes only here, except for two report figures (see Outputs).

## What differs from the main pipeline
- Each epoch, every train image uses one of its 8 dihedral variants (4 rotations, with or without a horizontal flip), chosen at random with a fixed seed.
- A new `StandardScaler` is fit on all 8 variants of the train images.

Everything else is the same: frozen ResNet-18, MLP head from `configs/head.yaml`, `l2d_loss`, pathologist predictions, epoch selection, Chow calibration, seeds 0-4, and the existing val and test embeddings.

## How to run
Use the `l2d` Jupyter kernel and run the notebooks in order from this folder. Each takes under a minute.
1. `1_extract_augmented.ipynb`: embeds the 8 variants. Stops if variant 0 does not match `embeddings/train.npz`.
2. `2_training_aug.ipynb`: trains the heads and shows val results. First checks that, with augmentation off, it reproduces the main pipeline's saved heads.
3. `3_results_aug.ipynb`: test evaluation, figures, and a comparison with the main results.

Notebooks 2 and 3 need the main pipeline's outputs in `results/`.

## Outputs
- `embeddings/train_aug.npz`: `X` (1740, 8, 512), `y`, `c`, `names`, `variants`
- `results/seed{k}/`: heads, scaler, Chow lambda, pathologist predictions, val predictions and metrics
- `results/summary.csv`, `paired_differences.csv`, `chow_lambdas.csv`, `records.parquet`: same formats as the main `results/`
- `results/augmented_minus_main.csv`: paired differences from the main pipeline with 95% CIs
- `figures/aug_fig1` to `aug_fig5`
- `make_report_figures.py` writes `fig6_aug_synergy.png` and `fig7_aug_variants.png` to the repo root `figures/`, from the saved CSVs only

`embeddings/` and `results/` are git-ignored by the repo's existing rules.

## Caution
The main test results were already known when this experiment was run, so treat the comparison as exploratory. Do not use it to choose the final model.
