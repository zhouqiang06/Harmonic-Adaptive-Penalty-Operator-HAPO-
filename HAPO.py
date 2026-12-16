
import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LinearRegression


def powerSum(freqs):
    """Vectorized sum of Euclidean norms of coefficient pairs."""
    freqs = np.asarray(freqs, dtype=np.float64)

    if freqs.size % 2 != 0:
        raise ValueError("Length of freqs must be even.")

    pairs = freqs.reshape(-1, 2)
    return np.linalg.norm(pairs, axis=1).sum()


class HAPOLinearModel:
    """
    Optimized HAPO harmonic linear model.

    Main improvements:
      - Analytical objective gradient
      - Vectorized harmonic penalty
      - Cached harmonic frequency weights
      - No unnecessary model-state updates during optimization
      - Efficient detrending and normalization
    """

    def __init__(
        self,
        alpha=1.0,
        sample_weights=None,
        coef_init=None,
        max_iter=1000,
        deTrend=False,
        normalize=True,
        time_x=None,
        aprox_max=None,
        aprox_min=None
    ):
        self.alpha = alpha
        self.coef_ = None
        self.coef_init = coef_init
        self.max_iter = max_iter
        self.sample_weights = sample_weights
        self.deTrend = deTrend
        self.normalize = normalize
        self.aprox_max = aprox_max
        self.aprox_min = aprox_min
        self.time_x = time_x

        self.max_freq = 0
        self.freq_list = None
        self.trend_model = None

        # Internal cached arrays
        self.X = None
        self.Y = None
        self._n = None
        self._pair_weights = None
        self._scale = 1.0
        self._offset = 0.0

    def predict_harm(self, X):
        return np.asarray(X) @ self.coef_

    def predict(self, X, time_pred=None):

        prediction = self.predict_harm(X)

        if self.normalize:
            prediction = (
                prediction * self._scale + self._offset
            )

        if self.deTrend:
            if time_pred is None:
                raise ValueError(
                    "Please provide time_pred for prediction."
                )

            time_pred = np.asarray(time_pred).reshape(-1, 1)

            trend = self.trend_model.predict(time_pred)
            trend_mean = np.mean(
                self.trend_model.predict(
                    np.asarray(self.time_x).reshape(-1, 1)
                )
            )

            prediction = trend - trend_mean + prediction

        return prediction

    def model_sse(self):
        residual = self.predict_harm(self.X) - self.Y
        return np.dot(residual, residual)

    def model_error(self):
        residual = self.predict_harm(self.X) - self.Y

        if self.sample_weights is not None:
            return np.sum(
                self.sample_weights * residual**2
            )

        return np.sum(residual**2)

    def _penalty_and_gradient(self, coef):

        # Exclude intercept
        pairs = coef[1:].reshape(-1, 2)

        # Euclidean norm for each harmonic pair
        norms = np.linalg.norm(pairs, axis=1)

        p1 = np.sum(norms)

        # Weighted harmonic penalty
        weighted_pairs = pairs * self._pair_weights[:, None]
        weighted_norms = np.linalg.norm(
            weighted_pairs, axis=1
        )

        p2 = np.sum(weighted_norms)

        # Analytical gradient of P1
        grad_p1 = np.zeros_like(pairs)

        valid = norms > 1e-12
        grad_p1[valid] = (
            pairs[valid] / norms[valid, None]
        )

        # Analytical gradient of P2
        grad_p2 = np.zeros_like(pairs)

        valid2 = weighted_norms > 1e-12

        grad_p2[valid2] = (
            self._pair_weights[valid2, None] ** 2
            * pairs[valid2]
            / weighted_norms[valid2, None]
        )

        penalty = (
            np.abs(1.0 - p1)
            + self.alpha * p2
        )

        # Subgradient of absolute value
        sign = np.sign(1.0 - p1)

        grad_penalty = (
            -sign * grad_p1
            + self.alpha * grad_p2
        )

        # Include intercept gradient (zero)
        full_gradient = np.zeros_like(coef)
        full_gradient[1:] = grad_penalty.ravel()

        return penalty, full_gradient

    def d1_regularized_loss(self, coef):

        coef = np.asarray(coef)

        residual = self.X @ coef - self.Y

        sse = np.dot(residual, residual)

        penalty, _ = self._penalty_and_gradient(coef)

        return sse * penalty / (2.0 * self._n)

    def objective_gradient(self, coef):

        coef = np.asarray(coef)

        residual = self.X @ coef - self.Y

        sse = np.dot(residual, residual)

        penalty, grad_penalty = (
            self._penalty_and_gradient(coef)
        )

        # Gradient of SSE/(2*n)
        grad_sse = (
            self.X.T @ residual
        ) / self._n

        # Product rule
        gradient = (
            grad_sse * penalty
            + (sse / (2.0 * self._n)) * grad_penalty
        )

        return gradient

    def est_trend(self):

        self.trend_model = LinearRegression()

        self.trend_model.fit(
            np.asarray(self.time_x).reshape(-1, 1),
            self.Y
        )

        trend = self.trend_model.predict(
            np.asarray(self.time_x).reshape(-1, 1)
        )

        self.Y = self.Y - trend + np.mean(trend)

    def est_norm(self):

        self.Y = (
            self.Y - self.aprox_min
        ) / self._scale

    def fit(self, X, y):

        # Convert to efficient numerical arrays
        self.X = np.ascontiguousarray(
            X, dtype=np.float64
        )

        self.Y = np.asarray(
            y, dtype=np.float64
        ).reshape(-1).copy()

        self._n = self.Y.shape[0]

        if self.X.shape[0] != self._n:
            raise ValueError(
                "X and y must have the same number of observations."
            )

        if self.X.shape[1] < 3 or (
            self.X.shape[1] - 1
        ) % 2 != 0:
            raise ValueError(
                "X must contain one intercept column "
                "followed by complete harmonic pairs."
            )

        self.max_freq = (self.X.shape[1] - 1) // 2

        # Harmonic frequency weights
        self._pair_weights = np.arange(
            1, self.max_freq + 1,
            dtype=np.float64
        )

        self.freq_list = np.repeat(
            self._pair_weights, 2
        )

        # Detrending
        if self.deTrend:

            if self.time_x is None:
                raise ValueError(
                    "time_x must be provided when deTrend=True."
                )

            if len(self.time_x) != self._n:
                raise ValueError(
                    "time_x and y must have the same length."
                )

            self.est_trend()

        # Normalization limits
        if self.aprox_max is None:
            self.aprox_max = np.percentile(
                self.Y, 99
            )

        if self.aprox_min is None:
            self.aprox_min = np.percentile(
                self.Y, 1
            )

        self._scale = (
            self.aprox_max - self.aprox_min
        )

        self._offset = self.aprox_min

        if self._scale == 0:
            self.coef_ = np.zeros(
                self.X.shape[1]
            )
            self.coef_init = self.coef_.copy()
            return self

        # Normalize response
        if self.normalize:
            self.est_norm()

        # Initialize coefficients
        if self.coef_init is None:

            self.coef_init = np.concatenate([
                [np.mean(self.Y) / 2.0],
                np.random.random_sample(
                    self.X.shape[1] - 1
                )
            ])

        else:
            self.coef_init = np.asarray(
                self.coef_init,
                dtype=np.float64
            ).copy()

        if self.coef_init.size != self.X.shape[1]:
            raise ValueError(
                "coef_init must match the number of columns in X."
            )

        # BFGS with analytical gradient
        res = minimize(
            fun=self.d1_regularized_loss,
            x0=self.coef_init,
            jac=self.objective_gradient,
            method="BFGS",
            options={
                "maxiter": self.max_iter,
                "gtol": 1e-6
            }
        )

        self.coef_ = res.x
        self.coef_init = res.x.copy()

        self.optimization_result_ = res
        self.n_iter_ = res.nit
        self.success_ = res.success

        return self
