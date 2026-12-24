# Learning to Defer to Pathologists under Stain Shift (MHIST)

### Final project for Human-in-the-Loop Machine Learning.

- MHIST data was requested from https://bmirds.github.io/MHIST/
- `notebook/` includes data exploration, resnet embedding extraction, stain shift, training and evalutating results
- `figures/` includes all the figures in the final report (figure number might not match)
- `image_augmentation/` includes additional code for running the image rotation/flips for training and sensitivity analysis
- `src/` – dataset, stain shift, simulated pathologist, L2D loss, Chow's rule, metrics
- `scripts/` – embedding extraction, training, and test evaluation

`embeddings/` and `results/` are not tracked; running the notebooks/scripts in order recreates them.

### Package versions
Python 3.12.4, torch 2.16.0, torchvision 0.29.2, scikit-image 0.26.0, scikit-learn 1.10.0, numpy 2.5.5, pandas 3.1.2 (Apple-silicon GPU via MPS)

