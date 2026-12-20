# Linear regression, PCA and kernel features

Implement regression and principal component analysis directly, then explore how feature maps change a model’s capacity. The notebooks connect dimensionality reduction and nonlinear fitting to the risk of overfitting.

## Feature maps on generated data

[Feature maps](class4/TP4.2-FeatureMaps.ipynb) runs without the missing instructor helper. The replacement generates a radial signal with Gaussian noise. It uses 200 training points and 1,000 independently generated test points. These results belong to the new synthetic example.

| Representation | Classification accuracy | Regression MSE |
|---|---:|---:|
| Linear | 43.6% | 0.18216 |
| Quadratic | 98.4% | 0.00260 |

The quadratic map explicitly contains the squared terms used to generate the target. The notebook checks gradient descent against a least-squares solution and plots learning curves. A separate two-moons example fits the scaler on the training partition only.

## What’s inside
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
