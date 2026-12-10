import numpy as np
import xarray as xr
from scipy.stats import pearsonr, spearmanr, rankdata
from functools import partial
from collections import defaultdict
from inspect import signature
from scipy.stats import sem

from brainmodel_utils.core.device import cuda_context


def upper_tri(X):
    """Returns upper triangular part due to symmetry of RSA.
        Excludes diagonal as generally recommended:
        https://www.sciencedirect.com/science/article/pii/S1053811916308059"""
    return X[np.triu_indices_from(X, k=1)]


def rsm(X):
    return np.corrcoef(X)


def rdm(X):
    return 1 - rsm(X)


def input_checker_2d(X, Y):
    assert X.ndim == 2
    if isinstance(X, xr.DataArray):
        # provide an extra layer of security for xarrays, last dimension has to be "units"
        # assert X.dims[0] == "stimuli"
        assert X.dims[1] == "units"
    assert np.isfinite(X).all()

    assert Y.ndim == 2
    if isinstance(Y, xr.DataArray):
        # provide an extra layer of security for xarrays, last dimension has to be "units"
        # assert Y.dims[0] == "stimuli"
        assert Y.dims[1] == "units"
    assert np.isfinite(Y).all()


def sphalf_input_checker(X, Y, X1, X2, Y1, Y2, dim_val=2):
    if dim_val == 2:
        input_checker_2d(X=X, Y=Y)

    assert X.ndim == dim_val
    assert Y.ndim == dim_val
    assert X1.ndim == dim_val
    assert X2.ndim == dim_val
    assert Y1.ndim == dim_val
    assert Y2.ndim == dim_val
    # ensure number of stimuli is the same
    assert X.shape[0] == Y.shape[0]
    # split halves
    assert X.shape == X1.shape
    assert X1.shape == X2.shape
    assert Y.shape == Y1.shape
    assert Y1.shape == Y2.shape
    # assert finiteness
    assert np.isfinite(X1).all()
    assert np.isfinite(X2).all()
    assert np.isfinite(Y1).all()
    assert np.isfinite(Y2).all()


def rsa(X, Y, mat_type="rdm", metric="pearsonr"):
    input_checker_2d(X=X, Y=Y)

    if mat_type.lower() == "rdm":
        mat_func = rdm
    elif mat_type.lower() == "rsm":
        mat_func = rsm
    else:
        raise ValueError
    rep_X = upper_tri(mat_func(X))
    rep_X = rep_X.flatten()
    rep_Y = upper_tri(mat_func(Y))
    rep_Y = rep_Y.flatten()
    metric_func = str_to_metric_func(metric)
    return metric_func(rep_X, rep_Y)


def str_to_metric_func(name):
    if name == "pearsonr":
        metric_func = pearsonr
    elif name == "spearmanr":
        metric_func = spearmanr
    elif name == "rsa_pearsonr":
        metric_func = partial(rsa, metric="pearsonr")
    elif name == "rsa_spearmanr":
        metric_func = partial(rsa, metric="spearmanr")
    else:
        raise ValueError
    return metric_func


_PEARSON_HAS_AXIS = "axis" in signature(pearsonr).parameters


def _scipy_pearson(X, Y):
    if X.ndim == 1:
        return pearsonr(X, Y)[0]
    if _PEARSON_HAS_AXIS:
        # Contiguous sample vectors preserve the scalar summation order.
        return pearsonr(np.asfortranarray(X), np.asfortranarray(Y), axis=0)[0]
    return np.array([pearsonr(x, y)[0] for x, y in zip(X.T, Y.T)])


def _cuda_pearson(X, Y):
    """Batch regular columns on CUDA and defer numerical edge cases to SciPy."""
    precision = np.finfo(X.dtype)
    with cuda_context() as torch:
        def normalize(values):
            values = torch.as_tensor(np.ascontiguousarray(values), device="cuda")
            mean = values.mean(dim=0)
            centered = values - mean
            scale = centered.abs().amax(dim=0)
            norm = scale * torch.linalg.vector_norm(centered / scale, dim=0)
            special = ((values == values[0]).all(dim=0) | ~norm.isfinite()
                       | (norm < precision.tiny) | (norm < precision.eps ** .75 * mean.abs()))
            return centered / norm, special

        x, special_x = normalize(X)
        y, special_y = normalize(Y)
        r = (x * y).sum(dim=0).clamp(-1, 1)
        # Spearman–Brown is singular at −1, so use reference rounding near it.
        special = special_x | special_y | ~r.isfinite() | (r <= -1 + 8 * precision.eps)
        result = r.masked_fill_(special, float("nan")).cpu().numpy()
    special = np.isnan(result)
    if special.any():
        if X.ndim == 1:
            return _scipy_pearson(X, Y)
        result[special] = _scipy_pearson(X[:, special], Y[:, special])
    return result[()] if X.ndim == 1 else result


def column_correlation(X, Y, metric="pearsonr", device="cpu"):
    """Pearson or Spearman correlation for corresponding columns (or vectors)."""
    X, Y = np.asarray(X), np.asarray(Y)
    if X.shape != Y.shape:
        raise ValueError("Correlation inputs must have the same shape.")
    if metric == "spearmanr":
        if X.shape[0] < 2:
            return np.full(X.shape[1:], np.nan)[()]
        # The reference ranks ties on CPU, including ties in an RSA matrix.
        def ranks(values):
            result = rankdata(values, axis=0)
            return np.where(np.isnan(values).any(axis=0), np.nan, result)

        X, Y = ranks(X), ranks(Y)
    elif metric != "pearsonr":
        raise ValueError(f"Unsupported correlation metric: {metric}")
    if X.shape[0] < 2:
        raise ValueError("Correlation inputs must have at least two samples.")

    dtype = np.result_type(X.dtype, Y.dtype)
    if dtype.kind == "c":
        raise ValueError("Complex correlations are not supported.")
    if dtype.kind in "biu":
        dtype = np.dtype(np.float64)
    X, Y = X.astype(dtype, copy=False), Y.astype(dtype, copy=False)
    if device == "cuda" and X.shape[0] > 2 and dtype in (np.float16, np.float32, np.float64):
        return _cuda_pearson(X, Y)
    return _scipy_pearson(X, Y)


def concat_dict_sp(
    results_arr,
    partition_names=["train", "test"],
    agg_func=None,
    agg_func_axis=0,
    xarray_target=None,
    xarray_dims=None,
):

    results_dict = {}
    for p in partition_names:
        results_dict[p] = defaultdict(list)

    for res in results_arr:  # e.g. of length num_train_test_splits
        if res is not None:
            for p in partition_names:
                for metric_name, metric_value in res[p].items():
                    assert not isinstance(metric_value, dict)
                    results_dict[p][metric_name].append(metric_value)

    for p, v1 in results_dict.items():
        for metric_name, metric_value in v1.items():
            # e.g. turn list into np array of train_test_splits x neurons
            metric_value_concat = np.stack(metric_value, axis=0)
            if xarray_target is not None:
                assert xarray_dims is not None
                assert isinstance(xarray_dims, list)
                # RSA has one value per split. Regression retains the target-unit labels.
                coords = None
                if xarray_dims[-1] == "units":
                    assert xarray_target.shape[-1] == len(xarray_target.units)
                    assert metric_value_concat.shape[-1] == xarray_target.shape[-1]
                    coords = xarray_target.units.coords
                metric_value_concat = xr.DataArray(
                    metric_value_concat,
                    dims=xarray_dims,
                    coords=coords,
                )

            if agg_func is not None:
                metric_value_concat = agg_func(metric_value_concat, axis=agg_func_axis)
            results_dict[p][metric_name] = metric_value_concat

    return results_dict


def generic_trial_avg(source, trial_dim="trials", trial_axis=0, *, indices=None, chunk_size=None):
    assert source.ndim == 3
    if isinstance(source, xr.DataArray):
        X = (source if indices is None else source[indices]).mean(dim=trial_dim, skipna=True)
    elif chunk_size is not None and trial_axis == 0 and source.shape[-1] > chunk_size:
        X = np.concatenate([
            generic_trial_avg(source[..., start:start + chunk_size], indices=indices)
            for start in range(0, source.shape[-1], chunk_size)
        ], axis=-1)
    else:
        trials = source if indices is None else np.take(source, indices, axis=trial_axis)
        X = np.nanmean(trials, axis=trial_axis)
    return X


def get_splithalves(M, seed, *, chunk_size=None):
    if M.ndim == 2:
        # model features are deterministic
        return M, M
    else:
        assert M.ndim == 3
        rng = np.random.RandomState(seed=seed)
        n_rep = M.shape[0]
        ri = list(range(n_rep))
        rng.shuffle(ri)  # without replacement
        sphf_n_rep = n_rep // 2
        ri1 = ri[:sphf_n_rep]
        ri2 = ri[sphf_n_rep:]
        return tuple(generic_trial_avg(M, indices=ri, chunk_size=chunk_size) for ri in (ri1, ri2))


def template_pad_trials(template, pad_num_trials):
    assert isinstance(template, xr.DataArray)
    template_num_trials = len(template.trial_bootstrap_iters)
    # initialize nan array with this many copies of the template
    # to ensure we can subselect that many trials later
    num_rounds = (pad_num_trials // template_num_trials) + 1
    pad_resp_list = []
    for _ in range(num_rounds):
        curr_pad_resp = xr.zeros_like(template) + np.nan
        pad_resp_list.append(curr_pad_resp)
    pad_resp = xr.concat(pad_resp_list, dim="trial_bootstrap_iters")
    # subselect exactly how many trials we need
    pad_resp = pad_resp.isel(trial_bootstrap_iters=range(pad_num_trials))
    # concatenate this with the original template and return
    template_resp = xr.concat([template, pad_resp], dim="trial_bootstrap_iters")
    return template_resp


def xr_concat_trialalign(results_list):
    for res_idx, res in enumerate(results_list):
        assert isinstance(res, xr.DataArray)
        assert res.ndim == 3
        if res_idx == 0:
            agg_res = res
        else:
            # pad any trials that are less than the running maximum
            prev_num_trials = len(agg_res.trial_bootstrap_iters)
            curr_num_trials = len(res.trial_bootstrap_iters)
            if prev_num_trials < curr_num_trials:
                pad_num_trials = curr_num_trials - prev_num_trials
                agg_res = template_pad_trials(
                    template=agg_res, pad_num_trials=pad_num_trials
                )
            elif curr_num_trials < prev_num_trials:
                pad_num_trials = prev_num_trials - curr_num_trials
                res = template_pad_trials(template=res, pad_num_trials=pad_num_trials)

            # check splits are all aligned before concat
            assert xr.DataArray.equals(agg_res.train_test_splits, res.train_test_splits)
            # concatenate across units, since stimuli and trials are lined up
            agg_res = xr.concat([agg_res, res], dim="units")
    return agg_res


def agg_results(res, mode="test", metric="r_xy_n_sb"):
    """Helper function to aggregate results across units, and report statistics across them"""
    agg_res = xr_concat_trialalign([res[a][mode][metric] for a in res.keys()])
    assert agg_res.ndim == 3
    agg_res = agg_res.mean(dim="trial_bootstrap_iters")
    agg_res = agg_res.mean(dim="train_test_splits")
    return (
        agg_res.median(dim="units", skipna=True).data,
        sem(agg_res.data, nan_policy="omit"),
    )


def weighted_sem(data, weights=None, ddof=None):
    """
    Calculate the standard error of the mean (SEM) for the given data, with
    optional weights and degrees of freedom (ddof) adjustment.

    Parameters
    ----------
    data : array_like
        An array of the data points.
    weights : array_like, optional
        An array of weights for the data points. If None, equal weights are
        assumed for all data points (unweighted case). Default is None.
    ddof : int, optional
        Degrees of freedom adjustment. If not specified, it defaults to 1 for
        the unweighted case and 0 for the weighted case. Default is None.

    Returns
    -------
    float
        The standard error of the mean.

    Notes
    -----
    This code was derived from interactions with GPT-4, and unit tested by me
    to ensure it matches `scipy.stats.sem()` in the unweighted/uniform weighted case.

    The standard error of the mean (SEM) is calculated using the general
    weighted formula:

        weighted_variance = average((data - weighted_mean)**2, weights=weights)
        sum_weights = sum(weights)
        effective_sample_size = (sum_weights ** 2) / sum(weights ** 2)
        weighted_sem = sqrt(weighted_variance / (effective_sample_size - ddof))

    where weighted_mean is the mean of the data with weights, and
    effective_sample_size is an estimate of the degrees of freedom based on
    the sum of the weights.

    If weights is None (unweighted case), equal weights are assumed for all
    data points. It is suggested to use ddof=1 for the unweighted case, which
    matches the behavior of scipy.stats.sem() with ddof=1.

    In the weighted case, it is suggested to use ddof=0, as there isn't a
    widely accepted standard for applying degrees of freedom in weighted data.

    The concept of degrees of freedom doesn't have a clear or widely accepted
    equivalent in the weighted case. In this implementation, we use the
    effective sample size to account for the degrees of freedom when ddof is
    provided. Keep in mind that this is not a widely adopted standard, and it
    may not be appropriate for all cases or applications.

    This is for several reasons:

    1. Different interpretations of weights: Weights can represent various aspects of the data,
       such as the importance, reliability, or frequency of the observations. The meaning of
       weights can vary depending on the context, which makes it challenging to establish a
       single, widely accepted standard for dealing with ddof in weighted data.

    2. Different objectives: When working with weighted data, the objectives may vary across
       applications. Some applications might emphasize the accuracy of the estimated mean, while
       others might prioritize minimizing the estimation variance. These different objectives can
       lead to different approaches to handling ddof in weighted data.

    3. Lack of an established consensus: In the unweighted case, the concept of degrees of freedom
       is well-understood and has a clear interpretation as the number of independent pieces of
       information that go into the estimation of a parameter (e.g., the mean). In the context of
       calculating variance or standard error, ddof is typically set to 1 to account for the
       degrees of freedom being "used" by estimating the mean. However, there isn't an established
       consensus on how to apply or adjust degrees of freedom in the weighted case. The concept of
       effective sample size has been proposed as an alternative, but it is not a widely adopted
       standard.

    Given these challenges, it's difficult to create a single, widely accepted standard for handling
    degrees of freedom in weighted data. As a result, different approaches and assumptions might be
    used depending on the specific problem and the goals of the analysis. In some cases, it might be
    appropriate to set ddof to zero, whereas in other cases, you might want to experiment with different
    ddof values or use alternative methods for handling degrees of freedom.
    """

    n = len(data)

    # if unweighted, either there are no weights passed in, or they are equal
    if (weights is None) or (len(np.unique(weights)) == 1):
        if ddof is None:
            ddof = 1

        if weights is None:
            weights = np.ones(n) / n
    else:
        if ddof is None:
            ddof = 0

    if len(data) != len(weights):
        raise ValueError("Data and weights must have the same length.")

    weighted_mean = np.average(data, weights=weights)
    variance = np.average((data - weighted_mean) ** 2, weights=weights)
    sum_weights = np.sum(weights)
    effective_sample_size = (sum_weights ** 2) / np.sum(weights ** 2)

    weighted_sem = np.sqrt(variance / (effective_sample_size - ddof))

    return weighted_sem
