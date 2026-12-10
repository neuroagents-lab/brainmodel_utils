import numpy as np
import xarray as xr
from joblib import Parallel, delayed

from brainmodel_utils.core.device import resolve_device
from brainmodel_utils.core.utils import make_list
from brainmodel_utils.metrics.utils import (
    column_correlation,
    concat_dict_sp,
    generic_trial_avg,
    get_splithalves,
    rdm,
    sphalf_input_checker,
    upper_tri,
)
from brainmodel_utils.neural_mappers import PipelineNeuralMap
from brainmodel_utils.neural_mappers.utils import generate_train_test_splits


def sb_correction(r):
    return (2.0 * r) / (1.0 + r)


def get_consistency_per_neuron(X, Y, X1, X2, Y1, Y2, metric="pearsonr", *, device="auto"):
    """Return the seven consistency components for vectors or matching unit columns.

    Columns represent target units. For RSA, pass the original sample-by-unit
    matrices and receive one representational correlation per input pair.
    """
    device = resolve_device(device)
    rsa = metric in ("rsa_pearsonr", "rsa_spearmanr")
    sphalf_input_checker(X, Y, X1, X2, Y1, Y2, dim_val=2 if rsa else X.ndim)
    if rsa:
        # Keep the reference RDM and its ties, especially for rank correlation.
        X, Y, X1, X2, Y1, Y2 = (upper_tri(rdm(np.asarray(a))) for a in (X, Y, X1, X2, Y1, Y2))
        metric = metric[4:]
    # The full responses give the numerator and the independent halves give the reliabilities.
    r_xy = column_correlation(X, Y, metric, device)
    r_xx = column_correlation(X1, X2, metric, device)
    r_yy = column_correlation(Y1, Y2, metric, device)
    with np.errstate(invalid="ignore", divide="ignore"):
        r_xx_sb = sb_correction(r_xx)
        r_yy_sb = sb_correction(r_yy)
        product = r_xx_sb * r_yy_sb
        denominator = np.where((product < 0) | np.isclose(product, 0), np.nan, np.sqrt(product))
        corrected = r_xy / denominator
    return {
        "r_xy_n_sb": corrected,
        "r_xx": r_xx,
        "r_xx_sb": r_xx_sb,
        "r_yy": r_yy,
        "r_yy_sb": r_yy_sb,
        "r_xy": r_xy,
        "denom_sb": denominator[()] if denominator.ndim == 0 else denominator,
    }


def _predict(X, Y, train, test, map_kwargs, source_cache):
    mapper = PipelineNeuralMap(**map_kwargs)
    extras = {} if source_cache is None else {"source_cache": source_cache}
    train_source, test_source = X[train], X[test]
    mapper.fit(train_source, Y[train], **extras)
    predictions = [mapper.predict(values) for values in (train_source, test_source)]
    assert all(pred.shape == (len(values), Y.shape[1])
               for pred, values in zip(predictions, (train_source, test_source)))
    return predictions


def get_linregress_consistency_persplit(
    X, Y, X1, X2, Y1, Y2, map_kwargs, train_idx, test_idx, metric="pearsonr", *,
    device="auto", _source_caches=None, _full_predictions=None,
):
    if map_kwargs is None:
        return
    device = resolve_device(device)
    sphalf_input_checker(X, Y, X1, X2, Y1, Y2)
    if metric in ("rsa_pearsonr", "rsa_spearmanr"):
        # Preserve the original RSA behavior of evaluating all conditions once.
        scores = get_consistency_per_neuron(X, Y, X1, X2, Y1, Y2, metric, device=device)
        return {partition: {name: np.atleast_1d(value) for name, value in scores.items()}
                for partition in ("train", "test")}

    assert isinstance(map_kwargs, dict)
    map_kwargs = dict(map_kwargs)
    map_kwargs.setdefault("device", device)
    options = map_kwargs.get("map_kwargs") or {}
    percentile = map_kwargs["map_type"].lower() == "percentile" and map_kwargs.get("factor_kwargs") is None
    cache_predictions = percentile and options.get("identity", True) and options.get("weights_save_nm") is None
    train_key = tuple(np.arange(X.shape[0])[train_idx])

    def predict(source, target):
        cache = None
        if percentile and _source_caches is not None:
            cache = _source_caches.setdefault((id(source), train_key), {})
        return _predict(source, target, train_idx, test_idx, map_kwargs, cache)

    if _full_predictions is not None and cache_predictions:
        key = (train_key, tuple(np.arange(X.shape[0])[test_idx]), options.get("device", map_kwargs["device"]))
        if key not in _full_predictions:
            _full_predictions[key] = predict(X, Y)
        full = _full_predictions[key]
    else:
        full = predict(X, Y)
    half1, half2 = predict(X1, Y1), predict(X2, Y2)
    return {
        partition: get_consistency_per_neuron(
            full[i], Y[indices], half1[i], half2[i], Y1[indices], Y2[indices], metric,
            device=device,
        )
        for i, (partition, indices) in enumerate((("train", train_idx), ("test", test_idx)))
    }


def _full_average(source, chunk_size=None):
    if source.ndim == 3:
        return generic_trial_avg(source, chunk_size=chunk_size)
    assert source.ndim == 2
    return source


class _PreparedSource:
    def __init__(self, source, full, halves, start_seed, chunk_size, cache_normalized_sources):
        self.source, self.full, self.halves = source, full, halves
        self.start_seed, self.chunk_size = start_seed, chunk_size
        self.normalizations = {} if cache_normalized_sources else None


def prepare_source_halves(source, *, num_bootstrap_iters, start_seed=1234, source_chunk_size=4096,
                          cache_normalized_sources=True):
    """Prepare reusable source responses for analyses of multiple target blocks.

    Pass the same, unmodified source and draw arguments to
    ``get_linregress_consistency(..., prepared_source=prepared)``. Averages are
    computed in blocks. Normalized percentile source matrices are cached lazily
    when enabled. Release the prepared object when finished with that source.
    """
    for name, value in (("num_bootstrap_iters", num_bootstrap_iters), ("source_chunk_size", source_chunk_size)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if source.ndim not in (2, 3) or min(source.shape) == 0 or (source.ndim == 3 and source.shape[0] < 2):
        raise ValueError("Source must contain a nonempty feature matrix or at least two trials.")
    full = _full_average(source, source_chunk_size)
    assert np.isfinite(full).all()
    halves = []
    for seed in range(start_seed, start_seed + num_bootstrap_iters):
        pair = get_splithalves(source, seed, chunk_size=source_chunk_size)
        halves.append(pair if all(np.isfinite(values).all() for values in pair) else None)
    return _PreparedSource(source, full, halves, start_seed, source_chunk_size, cache_normalized_sources)


def get_linregress_consistency_persphalftrial(
    source, target, map_kwargs, splits=None,
    num_train_test_splits=5, train_frac=0.8, metric="pearsonr", sphseed=0, *,
    device="auto", _full=None, _prepared=None, _full_predictions=None,
):
    device = resolve_device(device)
    chunk_size = _prepared.chunk_size if _prepared is not None else None
    X, Y = _full if _full is not None else (_full_average(source), _full_average(target))
    assert np.isfinite(X).all()
    if _prepared is None:
        source_halves = get_splithalves(source, seed=sphseed)
        if not all(np.isfinite(values).all() for values in source_halves):
            return
    else:
        source_halves = _prepared.halves[sphseed - _prepared.start_seed]
        if source_halves is None:
            return
    X1, X2 = source_halves

    assert target.ndim == 3 and np.isfinite(Y).all()
    Y1, Y2 = get_splithalves(target, seed=sphseed, chunk_size=chunk_size)
    if (not np.isfinite(Y1).all()) or (not np.isfinite(Y2).all()):
        return

    if splits is None:
        splits = generate_train_test_splits(num_stim=X.shape[0], num_splits=num_train_test_splits, train_frac=train_frac)
    assert isinstance(splits, list)
    if not isinstance(map_kwargs, list):
        assert isinstance(map_kwargs, dict)
        map_kwargs = make_list(map_kwargs, num_times=len(splits))
    return concat_dict_sp([
        get_linregress_consistency_persplit(
            X, Y, X1, X2, Y1, Y2, map_kwargs[s_idx], split["train"], split["test"], metric,
            device=device, _source_caches=None if _prepared is None else _prepared.normalizations,
            _full_predictions=_full_predictions,
        )
        for s_idx, split in enumerate(splits)
    ])


def get_linregress_consistency(
    source,
    target,
    map_kwargs,
    num_bootstrap_iters=1000,
    num_parallel_jobs=1,
    start_seed=1234,
    metric="pearsonr",
    splits=None,
    *,
    device="auto",
    prepared_source=None,
    **kwargs
):
    """
    The main function for computing the linear regression consistency (noise corrected)
    between source and target.

    Arguments:
    -------------------
    source: Either model features (stimuli x units), or neural features (trials x stimuli x units)
    target: Neural features (trials x stimuli x units), usually from a different animal if the source features are neural too.
    map_kwargs: Either a dict or a list of dicts (one per train/test split) specifying the linear regression parameters.
    num_bootstrap_iters: How many split-halves to compute.
    num_parallel_jobs: Number of parallel jobs to parallelize the outermost for loop over split-half trials.
    start_seed: Starting seed for generating split halves (for reproducibility).
    metric (optional): Correlation metric (across stimuli) used per neuron.
            Supported metrics: "pearsonr", "spearmanr", "rsa_pearsonr", "rsa_spearmanr"
    splits (optional): Your own list of {"train", "test"} split indices.
            If "splits" is None, you can additionally specify train_frac and num_train_test_splits to generate your own.

    device: Use "auto" to select CUDA when available, or choose "cpu" or "cuda" explicitly.
    prepared_source: Optional result of prepare_source_halves for reuse across target blocks.

    Returns (see README for full details):
    --------------------------------------
    dict
        A dictionary with two main keys, "train" and "test", each mapping to a dict containing:
        
        - "r_xy_n_sb": Noise-corrected (Spearman-Brown) per-neuron correlation 
                       indicating predictivity of the source for the target.
        - "r_xx", "r_xx_sb": Split-half correlation and Spearman-Brown–corrected
                            correlation for the source’s predicted responses.
        - "r_yy", "r_yy_sb": Split-half correlation and Spearman-Brown–corrected
                            correlation for the actual target responses.
        - "r_xy": Raw correlation between predicted and actual responses (uncorrected).
        - "denom_sb": Denominator for the noise-corrected correlation 
                      (i.e., sqrt(r_xx_sb * r_yy_sb)).

        Each of these values is shaped
        (num_bootstrap_iters, number_of_splits, number_of_units),
        or returned as an xarray.DataArray with labeled dimensions if the target is an xarray.
        The key "r_xy_n_sb" is typically the primary measure of interest.
    """
    device = resolve_device(device)
    if prepared_source is not None and (
        not isinstance(prepared_source, _PreparedSource) or source is not prepared_source.source
        or start_seed != prepared_source.start_seed or num_bootstrap_iters != len(prepared_source.halves)
    ):
        raise ValueError("Prepared source must match the input source, start seed, and number of draws.")
    chunk_size = None if prepared_source is None else prepared_source.chunk_size
    full = None
    if num_bootstrap_iters:
        X = _full_average(source) if prepared_source is None else prepared_source.full
        full = X, _full_average(target, chunk_size)
    draws = range(start_seed, start_seed + num_bootstrap_iters)
    if num_parallel_jobs == 0:
        raise ValueError("num_parallel_jobs must not be zero.")
    maps = map_kwargs if isinstance(map_kwargs, list) else [map_kwargs]
    gpu_map = any(
        isinstance(config, dict) and resolve_device(
            (config.get("map_kwargs") or {}).get("device", config.get("device", device))
        ) == "cuda"
        for config in maps
    )
    common = dict(splits=splits, metric=metric, device=device, _full=full,
                  _prepared=prepared_source, **kwargs)
    # A prepared cache belongs to the calling process. GPU calls share one device.
    if num_parallel_jobs == 1 or device == "cuda" or gpu_map or prepared_source is not None:
        predictions = {}
        results = [get_linregress_consistency_persphalftrial(
            source, target, map_kwargs, sphseed=seed, _full_predictions=predictions, **common,
        ) for seed in draws]
    else:
        results = Parallel(n_jobs=num_parallel_jobs)(
            delayed(get_linregress_consistency_persphalftrial)(
                source, target, map_kwargs, sphseed=seed, **common,
            ) for seed in draws
        )
    dims = ["trial_bootstrap_iters", "train_test_splits"]
    dims.append("representation" if metric in ("rsa_pearsonr", "rsa_spearmanr") else "units")
    return concat_dict_sp(results, xarray_target=target if isinstance(target, xr.DataArray) else None,
                          xarray_dims=dims)
