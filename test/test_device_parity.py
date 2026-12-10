import warnings

import numpy as np
import pytest
import xarray as xr
from scipy.stats import pearsonr, spearmanr
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge

from brainmodel_utils.metrics.consistency import get_linregress_consistency, prepare_source_halves
from brainmodel_utils.metrics.utils import column_correlation
from brainmodel_utils.neural_mappers import PercentileNeuralMap, PipelineNeuralMap
from brainmodel_utils.neural_mappers import percentile_neural_map

try:
    import torch
except ImportError:
    torch = None

HAS_CUDA = torch is not None and torch.cuda.is_available()
CUDA = pytest.mark.skipif(not HAS_CUDA, reason="requires CUDA-enabled PyTorch and a GPU")
DEVICES = ["cpu", pytest.param("cuda", marks=CUDA)]
SPLITS = [
    {"train": np.arange(15), "test": np.arange(15, 24)},
    {"train": np.arange(9, 24), "test": np.arange(9)},
]
SEED = 1234


def _linear(kind="Ridge", **kwargs):
    return {"map_type": "sklinear", "map_kwargs": {
        "regression_type": kind, "regression_kwargs": kwargs,
    }}


def _responses(dtype=np.float64, width=8):
    rng = np.random.RandomState(31)
    x = rng.normal(size=(24, width))
    y = x[:, :5] + .25 * (x @ rng.normal(size=(width, 5)))
    source = x + rng.normal(scale=.08, size=(5, *x.shape))
    target = y + rng.normal(scale=.08, size=(7, *y.shape))
    return source.astype(dtype), target.astype(dtype)


def _run(source, target, mapping, **overrides):
    options = dict(splits=SPLITS, num_bootstrap_iters=3, start_seed=SEED)
    options.update(overrides)
    return get_linregress_consistency(source, target, mapping, **options)


def _assert_results(actual, expected, tolerance=1e-10):
    assert actual.keys() == expected.keys()
    for partition in expected:
        assert actual[partition].keys() == expected[partition].keys()
        for key, values in expected[partition].items():
            assert actual[partition][key].shape == values.shape
            np.testing.assert_allclose(actual[partition][key], values, atol=tolerance,
                                       rtol=tolerance, equal_nan=True, err_msg=f"{partition}/{key}")


@CUDA
@pytest.mark.parametrize("dtype,tolerance", [(np.float64, 1e-9), (np.float32, 3e-5)])
@pytest.mark.parametrize("mapping,metric,width", [
    pytest.param({"map_type": "percentile"}, "pearsonr", 8, id="percentile"),
    pytest.param({"map_type": "percentile", "map_kwargs": {
        "percentile": 65, "identity": False, "regression_kwargs": {"alpha": .8},
    }}, "pearsonr", 8, id="percentile-with-ridge"),
    pytest.param(_linear(alpha=.8), "pearsonr", 8, id="ridge"),
    pytest.param(_linear(alpha=.8), "pearsonr", 128, id="ridge-wide"),
    pytest.param(dict(_linear(alpha=.8), factor_kwargs={"n_components": 3}),
                 "pearsonr", 8, id="ridge-after-factor-analysis"),
    pytest.param(_linear(alpha=1.1, solver="svd", fit_intercept=False), "pearsonr", 8, id="ridge-svd"),
    pytest.param(_linear("Lasso", alpha=.05), "pearsonr", 8, id="lasso"),
    pytest.param(_linear("ElasticNet", alpha=.05, l1_ratio=.4), "pearsonr", 8, id="elastic-net"),
    pytest.param({"map_type": "pls", "map_kwargs": {"n_components": 2}},
                 "pearsonr", 8, id="pls"),
    pytest.param({"map_type": "pls", "map_kwargs": {
        "n_components": 2, "fit_per_target_unit": True,
    }}, "pearsonr", 8, id="pls-per-target"),
    pytest.param({"map_type": "percentile"}, "spearmanr", 8, id="spearman"),
    pytest.param({"map_type": "identity"}, "rsa_pearsonr", 8, id="rsa-pearson"),
    pytest.param({"map_type": "identity"}, "rsa_spearmanr", 8, id="rsa-spearman"),
])
def test_cpu_and_cuda_match_for_every_mapping(mapping, metric, width, dtype, tolerance):
    source, target = _responses(dtype, width)
    cpu = _run(source, target, mapping, metric=metric, device="cpu")
    torch.cuda.reset_peak_memory_stats()
    allocated = torch.cuda.memory_allocated()
    cuda = _run(source, target, mapping, metric=metric, device="cuda")
    assert torch.cuda.max_memory_allocated() > allocated
    _assert_results(cuda, cpu, tolerance)


def test_auto_uses_available_device_and_cpu_can_be_requested():
    source, target = _responses()
    mapping = {"map_type": "percentile"}
    if HAS_CUDA:
        torch.cuda.reset_peak_memory_stats()
        allocated = torch.cuda.memory_allocated()
    cpu = _run(source, target, mapping, device="cpu")
    if HAS_CUDA:
        assert torch.cuda.max_memory_allocated() == allocated
    _assert_results(_run(source, target, mapping), cpu)
    if HAS_CUDA:
        assert torch.cuda.max_memory_allocated() > allocated
    else:
        with pytest.raises(RuntimeError, match="CUDA|cuda"):
            _run(source, target, mapping, device="cuda")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_percentile_matches_signed_max_ties_and_constant_fallback(device, dtype):
    x = np.random.RandomState(3).normal(size=20).astype(dtype)
    shifted = x.copy()
    shifted[1] += 0.3
    source = np.column_stack((x, -x, np.ones_like(x), -shifted, x))
    target = np.column_stack((x, np.ones_like(x)))
    model = PercentileNeuralMap(device=device, source_chunk_size=2, target_chunk_size=1)
    model.fit(source, target)
    held_out = np.arange(15.0).reshape(3, 5)
    np.testing.assert_array_equal(model.predict(held_out), held_out[:, [0, 4]])
    model.fit(source[:, [1, 3]], target[:, 0])
    np.testing.assert_array_equal(model.predict(held_out[:, [1, 3]]), held_out[:, [3]])


def _averages(recording):
    indices = np.random.RandomState(SEED).permutation(len(recording))
    halves = np.split(indices, [len(indices) // 2])
    return [recording.mean(axis=0), *(recording[idx].mean(axis=0) for idx in halves)]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("metric,correlate", [("pearsonr", pearsonr), ("spearmanr", spearmanr)])
@pytest.mark.parametrize("mapping", ["ridge", "percentile"])
def test_consistency_agrees_with_scalar_scipy_and_reference_maps(device, metric, correlate, mapping):
    source, target = _responses(width=64)
    train, test = SPLITS[0].values()
    xx, yy = _averages(source), _averages(target)
    if mapping == "ridge":
        config = _linear(alpha=.8)
        predictions = [Ridge(alpha=.8).fit(x[train], y[train]).predict(x) for x, y in zip(xx, yy)]
    else:
        config = {"map_type": "percentile"}
        predictions = []
        for x, y in zip(xx, yy):
            population = np.column_stack((x[train], y[train]))
            size = x.shape[1]
            matches = np.corrcoef(population, rowvar=False)[:size, size:].argmax(axis=0)
            predictions.append(x[:, matches])
    actual = _run(source, target, config, splits=SPLITS[:1],
                  num_bootstrap_iters=1, metric=metric, device=device)
    for partition, rows in [("train", train), ("test", test)]:
        preds = [prediction[rows] for prediction in predictions]
        observed = [y[rows] for y in yy]
        raw, mapping, target_reliability = [
            np.array([correlate(a, b)[0] for a, b in zip(left.T, right.T)])
            for left, right in [(preds[0], observed[0]), (preds[1], preds[2]), (observed[1], observed[2])]
        ]
        m_sb, t_sb = [2 * r / (1 + r) for r in (mapping, target_reliability)]
        denom = np.sqrt(m_sb * t_sb)
        expected = dict(r_xy=raw, r_xx=mapping, r_yy=target_reliability,
                        r_xx_sb=m_sb, r_yy_sb=t_sb, denom_sb=denom, r_xy_n_sb=raw / denom)
        assert actual[partition].keys() == expected.keys()
        for key, values in expected.items():
            np.testing.assert_allclose(actual[partition][key], values[None, None, :], atol=1e-10)


@pytest.mark.parametrize("device", DEVICES)
def test_pls_per_target_matches_independent_sklearn_fits(device):
    source, target = _responses()
    x, y = source.mean(axis=0), target.mean(axis=0)
    train, test = SPLITS[0].values()
    mapper = PipelineNeuralMap(map_type="pls", device=device, map_kwargs={
        "n_components": 2, "fit_per_target_unit": True, "scale": True,
    })
    mapper.fit(x[train], y[train])
    expected = np.column_stack([
        PLSRegression(n_components=2, scale=True).fit(x[train], column[train]).predict(x[test])
        for column in y.T
    ])
    np.testing.assert_allclose(mapper.predict(x[test]), expected, atol=1e-10)


@pytest.mark.parametrize("device", DEVICES)
def test_ridge_accepts_per_target_penalties_and_still_saves_weights(device, tmp_path):
    source, target = _responses(width=64)
    x, y = source.mean(axis=0), target.mean(axis=0)
    train, test = SPLITS[0].values()
    alpha = np.linspace(0.2, 1.5, y.shape[1])
    path = tmp_path / "ridge.npz"
    mapper = PipelineNeuralMap(map_type="sklinear", device=device, map_kwargs={
        "regression_kwargs": {"alpha": alpha}, "weights_save_nm": path,
    })
    mapper.fit(x[train], y[train])
    expected = Ridge(alpha=alpha).fit(x[train], y[train])
    np.testing.assert_allclose(mapper.predict(x[test]), expected.predict(x[test]), atol=1e-10)
    with np.load(path) as weights:
        np.testing.assert_allclose(weights["arr_0"], expected.coef_, atol=1e-10)


def test_cpu_parallel_jobs_support_per_split_maps_and_skipped_splits():
    source, target = _responses()
    mapping = _linear(alpha=.8)
    actual = _run(source, target, [None, mapping], device="cpu", num_parallel_jobs=2)
    expected = _run(source, target, mapping, device="cpu", splits=SPLITS[1:])
    _assert_results(actual, expected)


@pytest.mark.parametrize("device", DEVICES)
def test_trial_skip_deterministic_source_labels_and_undefined_scores(device):
    source, target = _responses()
    source = source.mean(axis=0)
    target[..., 4] = 0
    target[3:, 0, 0] = np.nan
    labeled = xr.DataArray(target, dims=("trials", "stimuli", "units"),
                           coords={"units": ["a", "b", "c", "d", "e"]})
    mapping = {"map_type": "percentile"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = _run(source, labeled, mapping, num_bootstrap_iters=20, device=device)
        assert 0 < result["test"]["r_xy"].shape[0] < 20
        target[1:, 0, 0] = np.nan
        assert _run(source, target, mapping, device=device) == {"train": {}, "test": {}}
    for partition in result.values():
        assert partition["r_xy"].dims == ("trial_bootstrap_iters", "train_test_splits", "units")
        np.testing.assert_array_equal(partition["r_xy"].units, labeled.units)
        assert np.isnan(partition["r_xy_n_sb"].sel(units="e")).all()
        np.testing.assert_allclose(partition["r_xx"].isel(units=slice(0, 4)), 1, atol=1e-10)


@pytest.mark.parametrize("device", DEVICES)
def test_rsa_with_labeled_neurons_and_unequal_population_sizes(device):
    source, target = _responses()
    mapping = {"map_type": "identity"}
    labeled = xr.DataArray(target, dims=("trials", "stimuli", "units"))
    options = dict(metric="rsa_spearmanr", device=device,
                   splits=[{"train": np.array([], dtype=int), "test": np.arange(24)}])
    rsa = _run(source, labeled, mapping, **options)
    assert rsa["test"]["r_xy"].dims == ("trial_bootstrap_iters", "train_test_splits", "representation")
    _assert_results(rsa, _run(source, target, mapping, **options))


@pytest.mark.parametrize("device", DEVICES)
def test_noise_corrected_scores_are_not_clipped(device):
    source, _ = _responses()
    result = _run(source, source, {"map_type": "percentile"}, device=device)
    np.testing.assert_allclose(result["test"]["r_xy"], 1, atol=1e-10)
    assert (result["test"]["r_xy_n_sb"] > 1).all()


@pytest.mark.parametrize("device", DEVICES)
def test_two_sample_pearson_and_integer_source_preserve_signed_scores(device):
    source = np.arange(4)[:, None]
    target = np.tile(np.array([0, 1, 1, 0])[None, :, None], (5, 1, 1))
    result = _run(source, target, {"map_type": "percentile"}, num_bootstrap_iters=1,
                  splits=[{"train": np.arange(2), "test": np.arange(2, 4)}], device=device)
    np.testing.assert_array_equal(result["train"]["r_xy_n_sb"], [[[1.0]]])
    np.testing.assert_array_equal(result["test"]["r_xy_n_sb"], [[[-1.0]]])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype,large,tiny", [(np.float32, 1e37, 1e-39), (np.float64, 1e307, 1e-309)])
def test_pearson_matches_scipy_at_numeric_edges(device, dtype, large, tiny):
    x = np.arange(-5, 5, dtype=dtype)
    varied = np.array([3, 1, 6, 2, 4, 5, 8, 9, 7, 10], dtype=dtype)
    columns = np.column_stack((np.full(len(x), .12, dtype=dtype),
                               1 + x * np.finfo(dtype).eps, x * large, x * tiny, x))
    targets = np.column_stack((varied, varied, varied, varied, -x))
    with warnings.catch_warnings(record=True) as reference:
        warnings.simplefilter("always")
        expected = np.array([pearsonr(a, b)[0] for a, b in zip(columns.T, targets.T)])
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter("always")
        actual = column_correlation(columns, targets, device=device)
        last = column_correlation(columns[:, -1], targets[:, -1], device=device)
    required_warnings = {item.category for item in reference if "ConstantInput" in item.category.__name__}
    assert len(required_warnings) == 2  # Constant and near-constant fixtures both trigger SciPy's checks.
    assert required_warnings <= {item.category for item in observed}
    tolerance = 8 * np.finfo(dtype).eps
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=tolerance, equal_nan=True)
    assert np.ndim(last) == 0
    # A one-ULP change at -1 can switch the Spearman–Brown denominator to infinity.
    assert actual[-1] == last == expected[-1]


@pytest.mark.parametrize("device", DEVICES)
def test_two_point_pearson_matches_scipy_with_infinities(device):
    x = np.array([[0., np.inf, 1., 0.], [np.inf, np.inf, 0., 1.]])
    y = np.array([[0., 1., 0., 0.], [1., 0., 1., 1.]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = np.array([pearsonr(a, b)[0] for a, b in zip(x.T, y.T)])
        actual = column_correlation(x, y, device=device)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("source_kind", ["trials", "deterministic", "missing"])
@pytest.mark.filterwarnings("ignore:Mean of empty slice:RuntimeWarning")
def test_prepared_source_reuses_work_across_target_blocks(device, source_kind, monkeypatch):
    source, target = _responses(np.float32)
    if source_kind == "deterministic":
        source = np.round(source.mean(axis=0) * 32).astype(int)
    elif source_kind == "missing":
        source[2:, 0, 0] = np.nan
    mapping = {"map_type": "percentile"}
    options = dict(device=device, num_bootstrap_iters=7)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = _run(source, target, mapping, **options)
    if source_kind == "missing":
        assert 0 < expected["test"]["r_xy"].shape[0] < 7
    uncached = prepare_source_halves(source, num_bootstrap_iters=7, source_chunk_size=2,
                                     cache_normalized_sources=False)
    _assert_results(_run(source, target, mapping, prepared_source=uncached, **options), expected, 3e-6)
    prepared = prepare_source_halves(source, num_bootstrap_iters=7, source_chunk_size=2)
    blocks = [_run(source, target[..., :2], mapping, prepared_source=prepared, **options)]
    normalize = percentile_neural_map._normalize

    def normalize_target_only(values):
        assert values.shape[-1] < source.shape[-1], "warm cache normalized a source again"
        return normalize(values)

    with monkeypatch.context() as patch:
        patch.setattr(percentile_neural_map, "_normalize", normalize_target_only)
        blocks.append(_run(source, target[..., 2:], mapping, prepared_source=prepared, **options))
    combined = {partition: {
        key: np.concatenate([block[partition][key] for block in blocks], axis=-1)
        for key in expected[partition]
    } for partition in expected}
    _assert_results(combined, expected, tolerance=3e-6)
    with pytest.raises(ValueError, match="must match the input source"):
        _run(source.copy(), target, mapping, prepared_source=prepared, **options)


@CUDA
def test_cuda_honors_precision_under_autocast_and_restores_caller_setting():
    source, target = _responses(np.float32)
    mapping = {"map_type": "percentile"}
    expected = _run(source, target, mapping, device="cpu")
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("medium")
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            _assert_results(_run(source, target, mapping, device="cuda"), expected, 3e-6)
            assert torch.is_autocast_enabled()
        assert torch.get_float32_matmul_precision() == "medium"
    finally:
        torch.set_float32_matmul_precision(previous)
