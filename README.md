Deep Learning Demystified — Final Submission 2025
=================================================

How to build
------------

1. Install TeX distribution (TeX Live/MiKTeX) and `latexmk` if available.
2. From this folder, run:

```
latexmk -pdf paper.tex
```

This will produce `paper.pdf`.

Files
-----

- `paper.tex`: Main 5-page paper in TUM scientific style (Arial-like via helvet). Adjust sections but keep the structure.
- `figures/`: Place generated figures (`.pdf` or `.png`). Paths are already referenced.
- `appendix/`: Any code listings, datasets notes, ethical statement.

Dataset & Repro
---------------

- Default dataset: CIFAR-10 (downloaded automatically via torchvision) as a proxy for classroom activity categories.
- Provide a seed and exact preprocessing steps in the Methods subsection.

Notes
-----

- Keep the main text near 5 pages. Put extra tables/ablation/code in the appendix.
- Ensure figures are vector (`.pdf`) where possible; raster at 300 dpi if needed.


