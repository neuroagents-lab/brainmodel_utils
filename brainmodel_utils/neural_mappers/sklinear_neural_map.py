from contextlib import contextmanager
from numbers import Real

import numpy as np
import sklearn.linear_model as lm

from brainmodel_utils.core.device import cuda_context, resolve_device
from . import neural_map_base as nm

__all__ = ["SKLinearNeuralMap"]


class _RidgePredictor:
    """Dense ridge with a small sample-space solve for wide designs."""

    def __init__(self, X, Y, ridge, device):
        self.device = device
        self.dtype = np.dtype(np.float32 if X.dtype == np.float32 else np.float64)
        X = np.asarray(X, dtype=self.dtype)
        Y = np.asarray(Y, dtype=self.dtype)
        self.x_offset = X.mean(axis=0) if ridge.fit_intercept else 0
        self.y_offset = Y.mean(axis=0) if ridge.fit_intercept else 0
        self.dual = X.shape[0] < X.shape[1]
        with self._context() as xp:
            X = self._array(X - self.x_offset, xp)
            Y = self._array(Y - self.y_offset, xp)
            design = X if self.dual else X.T
            gram = design @ design.T
            indices = list(range(len(gram)))
            gram[indices, indices] += ridge.alpha
            self.solution = xp.linalg.solve(gram, Y if self.dual else design @ Y)
            self.train = X if self.dual else None

    @contextmanager
    def _context(self):
        if self.device == "cuda":
            with cuda_context() as torch:
                try:
                    yield torch
                except torch.linalg.LinAlgError as error:
                    raise np.linalg.LinAlgError(str(error)) from error
        else:
            yield np

    @staticmethod
    def _array(X, xp):
        return X if xp is np else xp.as_tensor(np.ascontiguousarray(X), device="cuda")

    def predict(self, X):
        dtype = np.float64 if np.asarray(X).dtype == np.float64 else self.dtype
        X = np.asarray(X, dtype=dtype) - self.x_offset
        if not np.isfinite(X).all():
            raise ValueError("Ridge prediction inputs must be finite")
        with self._context() as xp:
            X = self._array(X, xp)
            if xp is np:
                design = X @ self.train.T if self.dual else X
                predicted = design @ self.solution
            else:
                design = X @ self.train.to(X.dtype).T if self.dual else X
                predicted = (design @ self.solution.to(X.dtype)).cpu().numpy()
        return predicted + self.y_offset


class SKLinearNeuralMap(nm.NeuralMapBase):
    """
    This is the implementation for performing linear regression between source and target.
    """

    def __init__(
        self, regression_type="Ridge", regression_kwargs={}, weights_save_nm=None,
        device="auto",
    ):
        super(SKLinearNeuralMap, self).__init__()
        self.device = resolve_device(device)
        self._regression_type = regression_type
        self._regression_kwargs = regression_kwargs
        self._mapper = None
        self._weights_save_nm = weights_save_nm
        self._weights = None

    def fit(self, X, Y):
        # If target is a one-dimensional vector, make it into a column vector
        if Y.ndim == 1:
            Y = Y[:, np.newaxis]

        assert (
            X.shape[0] == Y.shape[0]
        ), f"Features and targets sample dimension does not match: {X.shape} and {Y.shape}"
        assert X.ndim == Y.ndim == 2

        self._n_source = X.shape[1]
        self._n_targets = Y.shape[1]

        mapper = getattr(lm, self._regression_type)(**self._regression_kwargs)
        if (
            isinstance(mapper, lm.Ridge) and self._weights_save_nm is None
            and set(self._regression_kwargs) <= {"alpha", "fit_intercept", "solver"}
            and mapper.solver in ("auto", "cholesky")
            and isinstance(mapper.fit_intercept, (bool, np.bool_))
            and isinstance(mapper.alpha, Real) and 0 < mapper.alpha < np.inf
            and (self.device == "cuda" or X.shape[0] < X.shape[1])
            and min(X.shape) > 0 and Y.shape[1] > 0
            and np.asarray(X).dtype in (np.float32, np.float64)
            and np.asarray(Y).dtype in (np.float32, np.float64)
            and np.isfinite(np.asarray(X)).all() and np.isfinite(np.asarray(Y)).all()
        ):
            try:
                self._mapper = _RidgePredictor(np.asarray(X), np.asarray(Y), mapper, self.device)
            except np.linalg.LinAlgError:
                # Singular systems at machine precision use sklearn's solver fallback.
                self._mapper = mapper.fit(X, Y)
        else:
            self._mapper = mapper.fit(X, Y)
        if self._weights_save_nm is not None:
            self._weights = self._mapper.coef_
            # save after fitting
            print(f"Saving weights to {self._weights_save_nm}")
            np.savez(self._weights_save_nm, self._weights)

        self._fitted = True

    def predict(self, X):
        """
        Performs response prediction with features from test set.

        Inputs:
            X : (numpy.ndarray) of dimensions (num_stimuli, num_features)

        Returns:
            preds : (numpy.ndarray) of dimensions (num_stimuli, num_targets)
        """
        assert self._n_source is not None, "Fit procedure was not run."
        assert self._n_targets is not None, "Fit procedure was not run."
        assert self._mapper is not None, "Fit procedure was not run."
        assert self._fitted == True, "Fitting failed."
        assert (
            X.shape[1] == self._n_source
        ), f"Number of train features ({self._n_source}) does not align with number of test features ({X.shape[1]})"

        preds = self._mapper.predict(X)
        if preds.ndim == 1:
            preds = preds[:, np.newaxis]
        return preds
