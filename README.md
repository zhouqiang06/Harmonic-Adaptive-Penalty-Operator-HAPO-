# HAPO: Harmonic Regression with Amplitude-Based Regularization

## Overview

HAPO is a harmonic regression framework that combines Fourier-based time-series modeling with amplitude-based regularization.

This implementation separates the framework into two independent layers:

1. **`HAPOOptimizer`** – estimates harmonic regression coefficients by minimizing the HAPO objective function.
2. **`HAPOHarmonicRegression`** – provides a standard time-based harmonic regression interface, constructs the Fourier design matrix, handles optional detrending and normalization, and delegates coefficient estimation to `HAPOOptimizer`.

This separation makes the optimization algorithm independent of the time representation and harmonic design matrix. It also makes the optimizer reusable with other regression design matrices.

## Features

- Standard time-based interface: `fit(time, y)` and `predict(time)`.
- Automatic construction of harmonic regression design matrices.
- Configurable fundamental period and number of harmonics.
- Optional linear detrending.
- Optional response normalization using the 1st and 99th percentiles.
- Amplitude-based regularization across harmonic frequencies.
- Configurable regularization strength (`alpha`).
- User-specified initial coefficients.
- BFGS optimization using SciPy.
- Optional analytical subgradient implementation for performance experiments.
- Support for numeric and NumPy datetime inputs.

## Installation

The implementation requires Python and the following packages:

```bash
pip install numpy scipy scikit-learn
```

## Architecture

### 1. HAPOOptimizer

`HAPOOptimizer` is the core optimization layer. It accepts a design matrix `X` and response vector `y`, then estimates the regression coefficients.

It does not handle time conversion, frequency generation, detrending, or response scaling.

Basic usage:

```python
from hapo import HAPOOptimizer

optimizer = HAPOOptimizer(
    alpha=1.0,
    max_iter=1000
)

optimizer.fit(X, y)

coefficients = optimizer.coef_
predictions = optimizer.predict(X)

print("RMSE:", optimizer.model_rmse())
```

The design matrix must contain:

- One intercept column.
- An even number of harmonic columns.
- Consecutive sine/cosine pairs for each harmonic frequency.

For example, a model with three harmonics uses:

| Column | Variable |
|---|---|
| 0 | Intercept |
| 1 | sin(1 × phase) |
| 2 | cos(1 × phase) |
| 3 | sin(2 × phase) |
| 4 | cos(2 × phase) |
| 5 | sin(3 × phase) |
| 6 | cos(3 × phase) |

### 2. HAPOHarmonicRegression

`HAPOHarmonicRegression` provides a standard harmonic regression interface. Users provide observation times and response values; the class automatically constructs the harmonic design matrix.

Basic usage:

```python
from hapo import HAPOHarmonicRegression

model = HAPOHarmonicRegression(
    period=365.25,
    n_harmonics=6,
    alpha=1.0,
    max_iter=1000,
    trend=True,
    normalize=True
)

model.fit(time, y)

y_fitted = model.predict(time)
y_future = model.predict(future_time)

print("RMSE:", model.model_rmse())
```

## Parameters

### HAPOHarmonicRegression

| Parameter | Default | Description |
|---|---:|---|
| `period` | Required | Fundamental cycle length, expressed in the same units as the input time. |
| `n_harmonics` | Required | Number of harmonic frequencies. |
| `alpha` | 1.0 | Regularization strength. |
| `max_iter` | 1000 | Maximum number of BFGS iterations. |
| `trend` | False | Whether to estimate and remove a linear trend before harmonic fitting. |
| `normalize` | True | Whether to normalize the response using its 1st and 99th percentiles after detrending. |
| `coef_init` | None | Optional initial coefficient vector. |
| `sample_weights` | None | Retained for compatibility; not currently applied to the optimization objective. |
| `use_analytic_gradient` | False | Whether to use the analytical subgradient instead of SciPy's numerical gradient. |

### HAPOOptimizer

| Parameter | Default | Description |
|---|---:|---|
| `alpha` | 1.0 | Regularization strength. |
| `max_iter` | 1000 | Maximum number of optimization iterations. |
| `coef_init` | None | Initial coefficient vector. |
| `sample_weights` | None | Retained for compatibility; not currently used in the objective. |
| `normalize` | True | Retained as a configuration parameter. Response normalization is performed by the harmonic regression wrapper. |
| `use_analytic_gradient` | False | Selects analytical subgradient optimization instead of numerical-gradient BFGS. |

## Harmonic regression formulation

The harmonic regression model is:

\[
\hat{y}(t) =
\beta_0 +
\sum_{k=1}^{K}
\left[
a_k \sin\left(\frac{2\pi kt}{T}\right)
+
b_k \cos\left(\frac{2\pi kt}{T}\right)
\right]
\]

where:

- \(T\) is the fundamental period.
- \(K\) is the number of harmonics.
- \(a_k\) and \(b_k\) are the sine and cosine coefficients.
- \(\beta_0\) is the intercept.

The implementation uses the minimum training time as the phase origin:

\[
\phi(t) = \frac{2\pi(t-t_0)}{T}
\]

where \(t_0\) is the minimum training time.

The design matrix is constructed as:

\[
X =
[1,\sin(\phi),\cos(\phi),\ldots,
\sin(K\phi),\cos(K\phi)]
\]

## HAPO regularization objective

The HAPO objective combines the residual sum of squares with an amplitude-based regularization term:

\[
L(\boldsymbol{\beta}) =
\frac{\mathrm{SSE}}{2n}
\left[
|1-P_1|+\alpha P_2
\right]
\]

where:

\[
\mathrm{SSE} =
\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
\]

The first penalty term is:

\[
P_1 =
\sum_{k=1}^{K}\sqrt{a_k^2+b_k^2}
\]

The second penalty term is:

\[
P_2 =
\sum_{k=1}^{K}k\sqrt{a_k^2+b_k^2}
\]

The amplitude of harmonic \(k\) is:

\[
A_k = \sqrt{a_k^2+b_k^2}
\]

Thus, the regularization considers both the total harmonic amplitude and the frequency-weighted amplitude. Higher-frequency components receive stronger regularization.

The parameter `alpha` controls the strength of the frequency-weighted penalty.

## Examples

### Example 1: Annual harmonic regression

For a time series with daily observations and an annual cycle:

```python
import numpy as np
from hapo import HAPOHarmonicRegression

# Daily time values in days
time = np.arange(0, 365 * 5)

# Example response
y = (
    10
    + 2.5 * np.sin(2 * np.pi * time / 365.25)
    + 1.2 * np.cos(4 * np.pi * time / 365.25)
    + np.random.normal(0, 0.3, len(time))
)

model = HAPOHarmonicRegression(
    period=365.25,
    n_harmonics=6,
    alpha=1.0,
    trend=False,
    normalize=True
)

model.fit(time, y)

y_fitted = model.predict(time)

print("RMSE:", model.model_rmse())
```

### Example 2: Harmonic regression with linear detrending

For data containing a long-term linear trend:

```python
model = HAPOHarmonicRegression(
    period=365.25,
    n_harmonics=6,
    alpha=1.0,
    trend=True,
    normalize=True
)

model.fit(time, y)

y_fitted = model.predict(time)
```

When `trend=True`, the implementation:

1. Fits a linear regression to the original observations.
2. Removes the estimated trend while preserving the mean of the fitted trend.
3. Normalizes the detrended response if `normalize=True`.
4. Fits the harmonic model.
5. Restores the linear trend when making predictions.

### Example 3: NumPy datetime input

The wrapper also accepts NumPy datetime arrays:

```python
dates = np.arange(
    np.datetime64("2020-01-01"),
    np.datetime64("2025-01-01"),
    dtype="datetime64[D]"
)

model = HAPOHarmonicRegression(
    period=365.25,
    n_harmonics=6,
    alpha=1.0,
    trend=True
)

model.fit(dates, y)
y_fitted = model.predict(dates)
```

For datetime inputs, time is internally converted to days since the Unix epoch. Therefore, the period must be expressed in days.

### Example 4: Predicting future observations

The model can predict at arbitrary future time points:

```python
future_time = np.arange(365 * 5, 365 * 6)

y_future = model.predict(future_time)
```

The same fundamental period and phase origin used during fitting are retained for prediction.

### Example 5: Using a custom initial coefficient vector

The coefficient vector must contain one intercept followed by two coefficients per harmonic:

```python
n_harmonics = 6

initial_coef = np.zeros(1 + 2 * n_harmonics)

model = HAPOHarmonicRegression(
    period=365.25,
    n_harmonics=n_harmonics,
    alpha=1.0,
    coef_init=initial_coef
)

model.fit(time, y)
```

The supplied coefficients are interpreted on the scale of the response used internally by the optimizer. When normalization is enabled, they should therefore correspond to the normalized response.

## Choosing the fundamental period

The `period` parameter must use the same units as the input time.

| Time representation | Example period |
|---|---:|
| Daily observations, annual cycle | 365.25 |
| Daily observations, monthly approximation | 30.4375 |
| Hourly observations, daily cycle | 24 |
| Monthly observations, annual cycle | 12 |
| Time normalized over a 0–10 interval, one cycle per interval | 10 |

For example, if the time variable is measured in days and the dominant cycle is annual, use `period=365.25`.

The number of harmonics controls the complexity of the seasonal representation. Increasing `n_harmonics` allows more complex temporal patterns but may also increase overfitting and optimization difficulty.

## Optimization

The default optimizer is SciPy's BFGS algorithm with numerical gradients:

```python
model = HAPOHarmonicRegression(
    period=365.25,
    n_harmonics=6,
    alpha=1.0,
    max_iter=1000,
    use_analytic_gradient=False
)
```

An analytical subgradient implementation is also available:

```python
model = HAPOHarmonicRegression(
    period=365.25,
    n_harmonics=6,
    alpha=1.0,
    max_iter=1000,
    use_analytic_gradient=True
)
```

The analytical version may reduce objective-function evaluations, but the HAPO objective is not differentiable everywhere. Consequently, the two optimization modes may converge to different coefficient estimates.

For reproducibility and comparison with the original HAPO implementation, the numerical-gradient version is recommended as the initial reference.

Optimization information is available through:

```python
result = model.optimizer_.result_

print("Success:", result.success)
print("Message:", result.message)
print("Iterations:", result.nit)
print("Objective:", result.fun)
```

## Model evaluation

The wrapper provides:

```python
rmse = model.model_rmse()
sse = model.model_sse()
```

These metrics are calculated using predictions returned to the original response scale.

The underlying optimizer also provides:

```python
optimizer_rmse = model.optimizer_.model_rmse()
optimizer_sse = model.optimizer_.model_sse()
```

These latter metrics are calculated on the internally processed response scale.

## Compatibility with the original HAPO implementation

The new implementation is designed to preserve the original HAPO objective and coefficient ordering while providing a standard time-based interface.

The following elements are retained:

- Pairwise sine/cosine amplitude calculation.
- Frequency weights `[1, 1, 2, 2, ..., K, K]`.
- Original regularization formulation.
- Original random initialization rule when `coef_init=None`.
- BFGS optimization.
- Original detrending and percentile-normalization sequence.

For a strict comparison with the legacy implementation, ensure that both models use:

1. The same harmonic design matrix.
2. The same response preprocessing.
3. The same initial coefficient vector.
4. The same `alpha` and maximum iteration count.
5. The same optimization method.

The new time-based interface constructs its own design matrix. For exact equivalence with an existing design matrix based on normalized time, the period should match the time span used in that matrix.

For example, if the original design matrix was constructed using:

```python
t = (time - time.min()) / (time.max() - time.min())
```

then the equivalent period is:

```python
period = time.max() - time.min()
```

## Current limitations and considerations

- `sample_weights` is retained in the interface but is not currently applied to the HAPO optimization objective. This preserves the original implementation's behavior.
- The objective is nonconvex and nonsmooth. BFGS does not guarantee a global optimum.
- Different initial coefficients can lead to different fitted models.
- The analytical subgradient can produce different optimization trajectories from numerical-gradient BFGS.
- The current trend component is linear. Nonlinear trends would require an extension.
- Percentile normalization can be sensitive to extreme distributions and constant responses.
- The model assumes a fixed fundamental period. Time-varying periodicity is not currently modeled.

## Future development

The two-layer architecture provides a foundation for future improvements:

- Weighted least-squares and weighted HAPO optimization.
- More efficient analytical-gradient or alternative optimization algorithms.
- Improved coefficient initialization.
- Parallel parameter optimization.
- Additional trend models.
- Model selection for the number of harmonics and regularization strength.
- Performance benchmarking against the original implementation.

## License

Add the applicable project license here before distributing the software.

## Citation

If you use this implementation in scientific work, cite the associated HAPO method or software publication, if available. Add the appropriate bibliographic information here.
