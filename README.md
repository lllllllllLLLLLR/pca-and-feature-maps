# PCA and Nonlinear Feature Maps

Implement regression and principal component analysis directly, then explore how feature maps change a model’s capacity. The notebooks connect dimensionality reduction and nonlinear fitting to the risk of overfitting.

[Open the rank selection experiment](class4/TP4.1-PCA-from-scratch%2Boverfitting.ipynb) · [Project index](https://github.com/lllllllllLLLLLR/lllllllllLLLLLR#projects-by-research-area) · Nov – Dec 2025 source files · GitHub, Oct 2026

![Rank selection → Fit PCA on train → Project splits → Validate 8 ranks → Test once](docs/figures/method.svg)

## What to check

The 95% variance threshold gave 28 components. Validation selected 32 among eight candidates, but 28 was outside that grid. A direct comparison needs a run at 28.

Run the linked PCA notebook in order. It loads the bundled scikit-learn digits dataset and uses seed 42.

## Feature maps on generated data

[Feature maps](class4/TP4.2-FeatureMaps.ipynb) runs without the missing instructor helper. The replacement generates a radial signal with Gaussian noise. It uses 200 training points and 1,000 independently generated test points. These results belong to the new synthetic example.

| Representation | Classification accuracy | Regression MSE |
|---|---:|---:|
| Linear | 43.6% | 0.18216 |
| Quadratic | 98.4% | 0.00260 |

The quadratic map explicitly contains the squared terms used to generate the target. The notebook checks gradient descent against a least-squares solution and plots learning curves. A separate two-moons example fits the scaler on the training partition only.

## Choosing the dimension of a digit classifier

[The PCA experiment](class4/TP4.1-PCA-from-scratch+overfitting.ipynb) fits the mean and covariance on 1,077 training images. Preserving 95% of training variance took **28 components**. Classification gave a different selection criterion. Among eight candidate ranks, **32** gave the highest SVM validation accuracy on 360 images, with ties resolved in favor of the smaller rank. The selected model classified **356 of 360** held-out digits correctly (98.89%). This single split uses scikit-learn digits and seed 42. The notebook checks full-rank reconstruction and plots validation accuracy alongside training accuracy.

The [multivariate regression experiment](class1/TP1.2-%28Bonus%29-LinReg-d-dimensional.ipynb) compares gradient descent with NumPy least squares on simulated data. The intercept column is fixed at one. A feature-dependent step size keeps updates stable.

## What’s inside
- **Linear regression from scratch** — batch gradient descent on 1D data, generalised to `d` dimensions, and 3rd-order polynomial fitting with visualised loss contours.
- **PCA from scratch** — eigendecomposition of the covariance matrix, projection / reconstruction, and rank selection on handwritten digits.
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
