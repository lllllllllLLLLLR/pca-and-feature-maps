# Regression, PCA & Kernels from Scratch

Hands-on notebook solutions for the **Fundamentals of Pattern Recognition & Machine Learning (FPML)** course (M1). Linear regression from scratch, PCA from scratch, kernel feature maps, and the bias–variance / overfitting trade-off.

## Highlights
- **Linear regression from scratch** — batch gradient descent on 1D data, generalised to `d` dimensions, and 3rd-order polynomial fitting with visualised loss contours.
- **PCA from scratch** — eigendecomposition of the covariance matrix, projection / reconstruction, and an overfitting demo on synthetic moons.
- **Kernel feature maps** — explicit feature-map construction (`make_moons`) and 3D visualisation of the mapped space.
- All plots hand-rolled with `matplotlib`; no ML framework wrappers in the core derivation cells.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

## Layout
```
class1/
  TP1.1-LinearRegression-GradientDescent.ipynb
  TP1.2-(Bonus)-LinReg-d-dimensional.ipynb
  TP1.3-LinReg-3rd-order-Polynomial.ipynb
class4/
  TP4.1-PCA-from-scratch+overfitting.ipynb
  TP4.2-FeatureMaps.ipynb
```

## Notes
- Coursework / lab exercises for the FPML M1 course at Université Paris-Saclay.
- `TP4.2` imports a helper module `TP4_helper_function_dont_look` that was provided by the instructor and is intentionally not redistributed; the notebook still runs up to the cells that call it.
- CLASS2 and CLASS5 TPs were PDF-only (no code submitted); the examination folder contains only past exam PDFs.
