# Appendix

This appendix documents datasets, preprocessing, hyperparameters, commands, and seeds.

Dataset
-------
- CIFAR-10 (proxy for classroom activity categories).
- Downloaded automatically to `data/` by `torchvision.datasets.CIFAR10`.

Preprocessing
-------------
- Resize: 32x32 (original).
- Normalize: mean (0.4914, 0.4822, 0.4465), std (0.2023, 0.1994, 0.2010).
- Optional ColorJitter: brightness/contrast/saturation 0.3, hue 0.05.

Models
------
- SmallCNN (~0.3M params) and MobileNetV2-tiny (no pretrained weights).

Training
--------
- Optimizer: Adam, lr 3e-4, weight_decay 1e-4.
- Batch size 64, epochs 30, early-selection by best validation accuracy.
- Label smoothing alpha in {0.0, 0.05, 0.1, 0.2}.

Commands
--------
Baseline:
    python -m src.train --out-dir experiments/baseline --seed 42
Color jitter:
    python -m src.train --use-jitter --out-dir experiments/jitter --seed 42
Label smoothing:
    python -m src.train --label-smoothing 0.1 --out-dir experiments/smooth --seed 42

Each run writes CSV logs to `experiments/...` and saves the main plot to `figures/main_results.pdf` used by the paper.

Reproducibility
---------------
- Fixed seeds, deterministic PyTorch where feasible.
- Capture exact library versions with: `pip freeze > appendix/requirements.txt`.
