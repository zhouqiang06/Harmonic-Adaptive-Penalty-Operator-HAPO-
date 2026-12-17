
import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LinearRegression


def powerSum(freqs):
    """
    Original HAPO pairwise amplitude sum.

    The input must contain an even number of values, arranged as
    [sin_1, cos_1, sin_2, cos_2, ...].
    """
    freqs = np.asarray(freqs, dtype=float)

    if freqs.size % 2 != 0:
        raise ValueError("The number of harmonic coefficients must be even.")

    pairs = freqs.reshape(-1, 2)
    return np.sum(np.sqrt(np.sum(pairs ** 2, axis=1)))


# ============================================================
# Layer 1: HAPO coefficient optimizer
# ============================================================

class HAPOOptimizer:
    """
    Optimize HAPO coefficients for a supplied design matrix.

    This class is independent of time representation and harmonic
    design-matrix construction.

    The objective preserves the original HAPO formulation:

        L = SSE / (2*n) * (
                abs(1 - powerSum(beta_harmonics))
                + alpha * powerSum(beta_harmonics * frequency_weights)
            )

    Notes
    -----
    - BFGS uses SciPy's numerical gradient by default.
    - sample_weights is retained for API compatibility, but is not
      used in the legacy objective because the original implementation
      did not apply it during optimization.
    """

    def __init__(
        self,
        alpha=1.0,
        max_iter=1000,
        coef_init=None,
        sample_weights=None,
        normalize=True,
        use_analytic_gradient=False
    ):
        self.alpha = float(alpha)
        self.max_iter = int(max_iter)
        self.coef_init = (
            None if coef_init is None else np.asarray(coef_init, dtype=float).copy()
        )
        self.sample_weights = sample_weights
        self.normalize = normalize
        self.use_analytic_gradient = use_analytic_gradient

        self.coef_ = None
        self.result_ = None

    def _prepare(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)

        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional design matrix.")

        if X.shape[0] != y.size:
            raise ValueError("X and y must have the same number of observations.")

        if X.shape[1] < 3 or (X.shape[1] - 1) % 2 != 0:
            raise ValueError(
                "X must contain one intercept column followed by "
                "an even number of harmonic columns."
            )

        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
            raise ValueError("X and y must contain only finite values.")

        self.X_ = X
        self.y_ = y
        self.n_harmonics_ = (X.shape[1] - 1) // 2

        # Original frequency-weight convention:
        # [1, 1, 2, 2, ..., K, K]
        self.freq_weights_ = np.repeat(
            np.arange(1, self.n_harmonics_ + 1, dtype=float), 2
        )

    def objective(self, coef):
        coef = np.asarray(coef, dtype=float)

        residual = self.X_ @ coef - self.y_
        sse = np.dot(residual, residual)

        harmonic_coef = coef[1:]

        amplitude_sum = powerSum(harmonic_coef)
        frequency_penalty = powerSum(
            harmonic_coef * self.freq_weights_
        )

        penalty = (
            abs(1.0 - amplitude_sum)
            + self.alpha * frequency_penalty
        )

        return (sse / (2.0 * self.y_.size)) * penalty

    def objective_gradient(self, coef):
        """
        Optional analytical subgradient.

        This is provided for later performance experiments. Because
        the objective is nonsmooth, it is not used by default.
        """
        coef = np.asarray(coef, dtype=float)

        residual = self.X_ @ coef - self.y_
        n = self.y_.size

        sse = np.dot(residual, residual)
        penalty = (
            abs(1.0 - powerSum(coef[1:]))
            + self.alpha * powerSum(
                coef[1:] * self.freq_weights_
            )
        )

        # Gradient of SSE / (2*n)
        grad_sse = (self.X_.T @ residual) / n

        pairs = coef[1:].reshape(-1, 2)
        norms = np.linalg.norm(pairs, axis=1)

        grad_p1 = np.zeros_like(pairs)
        grad_p2 = np.zeros_like(pairs)

        nonzero = norms > 0
        grad_p1[nonzero] = pairs[nonzero] / norms[nonzero, None]

        frequencies = np.arange(
            1, self.n_harmonics_ + 1, dtype=float
        )
        grad_p2[nonzero] = (
            frequencies[nonzero, None]
            * pairs[nonzero]
            / norms[nonzero, None]
        )

        # Subgradient of abs(1 - P1).
        sign_term = np.sign(1.0 - powerSum(coef[1:]))

        grad_penalty_harm = (
            -sign_term * grad_p1
            + self.alpha * grad_p2
        ).reshape(-1)

        grad_penalty = np.concatenate(([0.0], grad_penalty_harm))

        return (
            grad_sse * penalty
            + (sse / (2.0 * n)) * grad_penalty
        )

    def fit(self, X, y):
        self._prepare(X, y)

        n_parameters = self.X_.shape[1]

        if self.coef_init is None:
            # Same initialization rule as the original implementation.
            initial_coef = np.append(
                np.mean(self.y_) / 2.0,
                np.random.random_sample(n_parameters - 1)
            )
        else:
            initial_coef = self.coef_init.copy()

        if initial_coef.size != n_parameters:
            raise ValueError(
                f"coef_init must contain {n_parameters} coefficients."
            )

        options = {"maxiter": self.max_iter}

        if self.use_analytic_gradient:
            result = minimize(
                self.objective,
                initial_coef,
                method="BFGS",
                jac=self.objective_gradient,
                options=options
            )
        else:
            # Default: preserve the original numerical-gradient BFGS behavior.
            result = minimize(
                self.objective,
                initial_coef,
                method="BFGS",
                options=options
            )

        self.result_ = result
        self.coef_ = result.x.copy()
        self.coef_init = self.coef_.copy()

        return self

    def predict(self, X):
        if self.coef_ is None:
            raise RuntimeError("Call fit() before predict().")

        X = np.asarray(X, dtype=float)
        return X @ self.coef_

    def model_sse(self):
        if self.coef_ is None:
            raise RuntimeError("Call fit() before model_sse().")

        residual = self.predict(self.X_) - self.y_
        return np.dot(residual, residual)

    def model_rmse(self):
        return np.sqrt(self.model_sse() / self.y_.size)


# ============================================================
# Layer 2: Standard time-based harmonic regression interface
# ============================================================

class HAPOHarmonicRegression:
    """
    Time-based harmonic regression using the HAPO optimizer.

    Example
    -------
    model = HAPOHarmonicRegression(
        period=365.25,
        n_harmonics=6,
        alpha=1.0,
        trend=True
    )

    model.fit(time, y)
    y_pred = model.predict(time)
    """

    def __init__(
        self,
        period,
        n_harmonics,
        alpha=1.0,
        max_iter=1000,
        trend=False,
        normalize=True,
        coef_init=None,
        sample_weights=None,
        use_analytic_gradient=False
    ):
        if period <= 0:
            raise ValueError("period must be greater than zero.")

        if n_harmonics < 1:
            raise ValueError("n_harmonics must be at least 1.")

        self.period = float(period)
        self.n_harmonics = int(n_harmonics)
        self.alpha = alpha
        self.max_iter = max_iter
        self.trend = trend
        self.normalize = normalize
        self.coef_init = coef_init
        self.sample_weights = sample_weights
        self.use_analytic_gradient = use_analytic_gradient

        self.optimizer_ = None
        self.coef_ = None
        self.trend_model_ = None

    @staticmethod
    def _convert_time(time):
        """
        Convert numeric or datetime-like inputs to floating-point time.

        Datetime inputs are represented as days since the Unix epoch.
        Therefore, period must also be expressed in days for datetime
        inputs (e.g., 365.25 for annual harmonics).
        """
        time = np.asarray(time)

        if np.issubdtype(time.dtype, np.datetime64):
            if np.any(np.isnat(time)):
                raise ValueError("time contains NaT values.")

            time_numeric = (
                time.astype("datetime64[ns]").astype(np.int64)
                / (86400.0 * 1e9)
            )
        else:
            time_numeric = np.asarray(time, dtype=float)

        time_numeric = time_numeric.reshape(-1)

        if not np.all(np.isfinite(time_numeric)):
            raise ValueError("time must contain only finite values.")

        return time_numeric

    def _design_matrix(self, time_numeric):
        """
        Construct [1, sin(1), cos(1), ..., sin(K), cos(K)].

        The phase origin is the minimum training time. This matches
        the common normalized-time construction when period equals
        the time span.
        """
        time_numeric = np.asarray(time_numeric, dtype=float).reshape(-1)

        phase = (
            2.0 * np.pi
            * (time_numeric - self.time_origin_)
            / self.period
        )

        X = np.ones(
            (time_numeric.size, 1 + 2 * self.n_harmonics),
            dtype=float
        )

        for k in range(1, self.n_harmonics + 1):
            X[:, 2 * k - 1] = np.sin(k * phase)
            X[:, 2 * k] = np.cos(k * phase)

        return X

    def fit(self, time, y):
        time_numeric = self._convert_time(time)
        y = np.asarray(y, dtype=float).reshape(-1)

        if time_numeric.size != y.size:
            raise ValueError("time and y must have the same length.")

        if time_numeric.size == 0:
            raise ValueError("At least one observation is required.")

        if not np.all(np.isfinite(y)):
            raise ValueError("y must contain only finite values.")

        self.time_origin_ = np.min(time_numeric)
        self.training_time_ = time_numeric.copy()
        self.training_y_ = y.copy()

        # ----------------------------------------------------
        # Step 1: Optional linear detrending
        # ----------------------------------------------------
        if self.trend:
            self.trend_model_ = LinearRegression()
            self.trend_model_.fit(
                time_numeric.reshape(-1, 1), y
            )

            trend_prediction = self.trend_model_.predict(
                time_numeric.reshape(-1, 1)
            )

            self.trend_mean_ = np.mean(trend_prediction)

            # Preserve the original HAPO detrending operation.
            y_work = y - trend_prediction + self.trend_mean_
        else:
            self.trend_model_ = None
            self.trend_mean_ = 0.0
            y_work = y.copy()

        # ----------------------------------------------------
        # Step 2: Response normalization
        # ----------------------------------------------------
        if self.normalize:
            self.aprox_max_ = np.percentile(y_work, 99)
            self.aprox_min_ = np.percentile(y_work, 1)

            if self.aprox_max_ == self.aprox_min_:
                raise ValueError(
                    "The 1st and 99th percentiles are equal; "
                    "HAPO normalization is not possible."
                )

            y_fit = (
                (y_work - self.aprox_min_)
                / (self.aprox_max_ - self.aprox_min_)
            )
        else:
            self.aprox_max_ = None
            self.aprox_min_ = None
            y_fit = y_work.copy()

        # ----------------------------------------------------
        # Step 3: Construct harmonic design matrix
        # ----------------------------------------------------
        X = self._design_matrix(time_numeric)

        # ----------------------------------------------------
        # Step 4: Delegate coefficient estimation to HAPO
        # ----------------------------------------------------
        self.optimizer_ = HAPOOptimizer(
            alpha=self.alpha,
            max_iter=self.max_iter,
            coef_init=self.coef_init,
            sample_weights=self.sample_weights,
            normalize=self.normalize,
            use_analytic_gradient=self.use_analytic_gradient
        )

        self.optimizer_.fit(X, y_fit)
        self.coef_ = self.optimizer_.coef_.copy()

        return self

    def predict(self, time):
        if self.coef_ is None:
            raise RuntimeError("Call fit() before predict().")

        time_numeric = self._convert_time(time)
        X = self._design_matrix(time_numeric)

        prediction = self.optimizer_.predict(X)

        # Return predictions to the original response scale.
        if self.normalize:
            prediction = (
                prediction * (self.aprox_max_ - self.aprox_min_)
                + self.aprox_min_
            )

        # Restore the fitted linear trend.
        if self.trend:
            trend_prediction = self.trend_model_.predict(
                time_numeric.reshape(-1, 1)
            )
            prediction = (
                prediction + trend_prediction - self.trend_mean_
            )

        return prediction

    def model_sse(self):
        if self.coef_ is None:
            raise RuntimeError("Call fit() before model_sse().")

        residual = self.predict(self.training_time_) - self.training_y_
        return np.dot(residual, residual)

    def model_rmse(self):
        return np.sqrt(
            self.model_sse() / self.training_y_.size
        )
