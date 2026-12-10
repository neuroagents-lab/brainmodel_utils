import numpy as np
import sklearn.linear_model as lm

from brainmodel_utils.core.device import array_context, resolve_device
from . import neural_map_base as nm

__all__ = ["PercentileNeuralMap"]


def _normalize(values):
    centered = values - values.mean(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return centered / np.linalg.norm(centered, axis=0)


def _best_sources(source, target, chunk_size, xp):
    """Find each target's first signed maximum across bounded source blocks."""
    n_source = source.shape[1]
    best = selected = None
    for start in range(0, n_source, chunk_size):
        block = source[:, start:start + chunk_size]
        # Keep the multiplication shape constant for identical columns appearing
        # in both full blocks and the final partial block.
        if block.shape[1] < chunk_size:
            if xp is np:
                block = np.pad(block, ((0, 0), (0, chunk_size - block.shape[1])),
                               constant_values=np.nan)
            else:
                block = xp.nn.functional.pad(block, (0, chunk_size - block.shape[1]),
                                             value=float("nan"))
        correlations = target.T @ block
        if xp is np:
            correlations[np.isnan(correlations)] = -np.inf
            indices = correlations.argmax(axis=1)
            values = np.take_along_axis(correlations, indices[:, None], axis=1)[:, 0]
        else:
            correlations.nan_to_num_(nan=-np.inf, neginf=-np.inf, posinf=np.inf)
            values, indices = correlations.max(dim=1)
        if best is None:
            best, selected = values, start + indices
        else:
            better = values > best
            best = xp.where(better, values, best)
            selected = xp.where(better, start + indices, selected)
    # Match the percentile mapper's rank-order fallback for wholly invalid columns.
    return xp.where(best == -np.inf, n_source - 1, selected)


class PercentileNeuralMap(nm.NeuralMapBase):
    """Select source units by signed training correlation for each target unit.

    Percentile 100 with ``identity=True`` predicts with the single best source.
    Other percentiles fit the requested sklearn regressor to each selected set.
    ``device`` selects NumPy (``cpu``) or optional PyTorch (``cuda``) for the
    correlation search. ``auto`` uses CUDA when available. Target chunks, and
    source chunks for identity mapping, bound the working correlation matrices.
    """

    def __init__(
        self,
        percentile=100,
        identity=True,
        regression_type="Ridge",
        regression_kwargs=None,
        weights_save_nm=None,
        device="auto",
        source_chunk_size=None,
        target_chunk_size=1024,
    ):
        super().__init__()
        assert not identity or percentile == 100, "Identity mapping requires percentile=100."
        for size in (source_chunk_size, target_chunk_size):
            if size is not None and (not isinstance(size, (int, np.integer)) or size < 1):
                raise ValueError("Chunk sizes must be positive integers.")
        self._regression_type = regression_type
        self._regression_kwargs = {} if regression_kwargs is None else regression_kwargs
        self._percentile = percentile
        self._identity = identity
        self._weights_save_nm = weights_save_nm
        self._weights = None
        self.device = resolve_device(device)
        self._source_chunk_size = source_chunk_size or (32768 if self.device == "cuda" else 4096)
        self._target_chunk_size = target_chunk_size or 1024
        self._mappers = None
        self._sources = None

    def _correlation_batches(self, X, Y, source_cache):
        dtype = np.result_type(X.dtype, Y.dtype)
        if dtype.kind not in "fc":
            dtype = np.dtype(np.float64)
        elif X.dtype.kind not in "fc" or Y.dtype.kind not in "fc":
            # NumPy normalizes integer inputs as float64 before promotion.
            dtype = np.result_type(dtype, np.float64)
        use_cuda = self.device == "cuda" and dtype in (np.float32, np.float64)
        source_chunk = min(X.shape[1], self._source_chunk_size)
        target_chunk = self._target_chunk_size
        if not self._identity:
            # An exact percentile needs all source correlations for each target.
            target_chunk = min(target_chunk, max(1, (64 << 20) // (X.shape[1] * dtype.itemsize)))
        with array_context("cuda" if use_cuda else "cpu") as xp:
            device = xp.cuda.current_device() if use_cuda else None
            cache_key = (device, dtype)
            as_array = (lambda array: xp.as_tensor(array, device="cuda")) if use_cuda else np.asarray
            source = source_cache.get(cache_key) if source_cache is not None else None
            if source is None:
                source = as_array(_normalize(X).astype(dtype, copy=False))
                if source_cache is not None:
                    source_cache[cache_key] = source
            for start in range(0, Y.shape[1], target_chunk):
                target = as_array(_normalize(Y[:, start:start + target_chunk]).astype(dtype, copy=False))
                result = (_best_sources(source, target, source_chunk, xp) if self._identity
                          else target.T @ source)
                yield result.cpu().numpy() if use_cuda else result

    def fit(self, X, Y, *, source_cache=None):
        """Fit on matched training rows. A source cache is reusable within one fit design."""
        X, Y = np.asarray(X), np.asarray(Y)
        if Y.ndim == 1:
            Y = Y[:, None]
        assert X.ndim == Y.ndim == 2
        assert X.shape[0] == Y.shape[0], "Source and target sample dimensions must match."
        self._n_source, self._n_targets = X.shape[1], Y.shape[1]
        batches = self._correlation_batches(X, Y, source_cache)
        if self._identity:
            self._mappers = (np.concatenate(list(batches)) if self._n_targets
                             else np.empty(0, dtype=np.intp))
        else:
            fallback = np.arange(self._n_source)
            fallback = np.flatnonzero(fallback >= np.percentile(fallback, self._percentile))
            self._mappers, self._sources = [], []
            model = getattr(lm, self._regression_type)
            for batch in batches:
                for corrs in batch:
                    threshold = np.nanpercentile(corrs, self._percentile)
                    indices = np.flatnonzero(corrs >= threshold)
                    if not indices.size:
                        indices = fallback
                    mapper = model(**self._regression_kwargs)
                    i = len(self._mappers)
                    mapper.fit(X[:, indices], Y[:, i:i + 1])
                    self._mappers.append(mapper)
                    self._sources.append(indices)

        if self._weights_save_nm is not None:
            weights = self._mappers if self._identity else [m.coef_ for m in self._mappers]
            if not self._identity and any(w.shape != weights[0].shape for w in weights):
                packed = np.empty(len(weights), dtype=object)
                packed[:] = weights
                weights = packed
            self._weights = weights
            print(f"Saving weights to {self._weights_save_nm}")
            np.savez(self._weights_save_nm, self._weights)
        self._fitted = True

    def predict(self, X):
        assert self._fitted, "Fit procedure was not run."
        X = np.asarray(X)
        assert X.ndim == 2 and X.shape[1] == self._n_source
        if not self._n_targets:
            return np.empty((len(X), 0))
        if self._identity:
            return X[:, self._mappers].astype(np.float64, copy=False)
        return np.column_stack([
            mapper.predict(X[:, indices]).reshape(-1)
            for mapper, indices in zip(self._mappers, self._sources)
        ]).astype(np.float64, copy=False)
