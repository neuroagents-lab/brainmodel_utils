import numpy as np

from brainmodel_utils.metrics.utils import column_correlation

__all__ = ["NeuralMapBase"]


class NeuralMapBase:
    def __init__(self, score_func="corr"):
        self._score_func = score_func
        self._fitted = False
        self._n_source = None
        self._n_targets = None

    def score(self, Y, Y_pred, score_func=None):

        if score_func is None:
            score_func = self._score_func

        if score_func == "corr":
            scores = self._correlation_score(Y, Y_pred)
        else:
            raise ValueError(f"{self._score_func} is not a supported score function.")

        return scores

    def _correlation_score(self, Y, Y_pred):
        """
        Score the predictions with the correlation metric.

        Input:
            Y      : (numpy.ndarray) (n_samples, n_targets) for actual values
                     (i.e., targets).
            Y_pred : (numpy.ndarray) (n_samples, n_targets) for predictions.

        Output:
            scores : (numpy.ndarray) Pearson correlations for the target units
        """
        assert Y.ndim == Y_pred.ndim == 2
        assert Y.shape == Y_pred.shape

        return column_correlation(Y, Y_pred, device=getattr(self, "device", "cpu")).astype(float)

    def _negemd_score(self, Y, Y_pred, M):
        """
        Score the predictions with the negative EMD metric.

        Input:
            Y      : (numpy.ndarray) (n_samples, n_targets) for actual values
                     (i.e., targets).
            Y_pred : (numpy.ndarray) (n_samples, n_targets) for predictions.
            M : (np.ndarray) (n_samples, n_samples) distance matrix.

        Output:
            score  : (float) Negative EMD across targets
        """
        from .utils import negemd

        assert Y.ndim == Y_pred.ndim == 2
        assert Y.shape == Y_pred.shape

        corrs = np.full(Y.shape[1], np.nan)
        for i in range(Y.shape[1]):
            if np.isnan(Y_pred[:, i]).sum() == 0:
                _corr = negemd(x=Y[:, i], y=Y_pred[:, i], M=M)
            else:
                _corr = np.nan
            corrs[i] = _corr

        return corrs

    def fit(self, X, Y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError
