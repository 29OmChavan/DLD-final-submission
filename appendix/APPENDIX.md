# Appendix: Implementation Details and Reproducibility

## Dataset and Preprocessing

**Dataset:** CIFAR-10 (50,000 training images, 10,000 test images, 10 classes)
- Automatically downloaded via `torchvision.datasets.CIFAR10`
- Images resized to 32×32 pixels
- Normalization: mean (0.4914, 0.4822, 0.4465), std (0.2023, 0.1994, 0.2010)

**Train/Validation Split:** 45,000/5,000 with fixed seed (42)

## Model Architecture

**SmallCNN (0.3M parameters):**
```python
Conv2d(3, 32, 3, padding=1) → BatchNorm2d(32) → ReLU → MaxPool2d(2)
Conv2d(32, 64, 3, padding=1) → BatchNorm2d(64) → ReLU → MaxPool2d(2)  
Conv2d(64, 128, 3, padding=1) → BatchNorm2d(128) → ReLU → Dropout(0.2)
AdaptiveAvgPool2d(1, 1) → Linear(128, 10)
```

## Training Configuration

- **Optimizer:** Adam (lr=3e-4, weight_decay=1e-4)
- **Batch Size:** 64
- **Epochs:** 30 with early stopping on validation accuracy
- **Seed:** 42 (fixed for reproducibility)

## Robustness Interventions

### Color Jitter Augmentation
```python
transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05)
```

### Label Smoothing
```python
# Target distribution modification
y_smooth = (1 - α) * one_hot(y) + (α/K) * ones
# where α = 0.1, K = 10 classes
```

## Experimental Commands

```bash
# Baseline
python -m src.train --out-dir experiments/baseline --seed 42

# Color Jitter
python -m src.train --use-jitter --out-dir experiments/jitter --seed 42

# Label Smoothing  
python -m src.train --label-smoothing 0.1 --out-dir experiments/smooth --seed 42
```

## Results Summary

| Method | Test Accuracy (%) | ECE (%) | Improvement |
|--------|------------------|---------|-------------|
| Baseline | 71.30 | 13.48 | - |
| + Color Jitter | 74.12 | 12.91 | +2.82% acc, -0.57% ECE |
| + Label Smoothing | 74.67 | 16.98 | +3.37% acc, +3.50% ECE |

## Reproducibility Checklist

- [x] Fixed random seeds (42)
- [x] Deterministic PyTorch operations where possible
- [x] Exact hyperparameters documented
- [x] Training/validation/test splits preserved
- [x] Model architecture specified
- [x] Evaluation metrics clearly defined
- [x] Code available in `src/train.py`

## Dependencies

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install pandas matplotlib
```

## File Structure

```
DLD/
├── paper_final.tex          # Main research paper
├── src/train.py            # Training implementation
├── experiments/            # Results and logs
│   ├── baseline/results.csv
│   ├── jitter/results.csv
│   └── smooth/results.csv
├── figures/                # Generated plots
│   └── main_results.pdf
└── appendix/               # This file
    └── APPENDIX.md
```

## Ethics and Limitations

- Uses public CIFAR-10 dataset (no privacy concerns)
- Proxy dataset may not reflect real classroom scenarios
- Synthetic evaluation shifts vs. natural distribution shifts
- Single seed evaluation (multi-seed recommended for production)


