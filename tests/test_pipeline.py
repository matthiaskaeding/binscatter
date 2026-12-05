import narwhals as nw
import pandas as pd
import pytest

from binscatter import binscatter, core
from binscatter.core import _clean_controls, add_regression_features, clean_df
from tests.conftest import DF_BACKENDS, convert_to_backend

DF_TYPE_PARAMS = [
    pytest.param(df_type) for df_type in [b for b in DF_BACKENDS if b != "pyspark"]
]
if "pyspark" in DF_BACKENDS:
    DF_TYPE_PARAMS.append(pytest.param("pyspark", marks=pytest.mark.pyspark))


def test_clean_controls_returns_tuple():
    assert _clean_controls(None) == ()
    assert _clean_controls("a") == ("a",)
    assert _clean_controls(["a", "b"]) == ("a", "b")


@pytest.mark.parametrize(
    "controls,expected",
    [([], ((), ())), (["z"], (("z",), ())), (["cat"], ((), ("cat",)))],
)
@pytest.mark.parametrize("df_type", DF_TYPE_PARAMS)
def test_clean_df_splits_controls(controls, expected, df_type):
    df_pd = pd.DataFrame({"x": [1, 2], "y": [2, 3], "z": [3, 4], "cat": ["a", "b"]})
    df = convert_to_backend(df_pd, df_type)
    df_lazy, is_lazy, numeric_controls, categorical_controls = clean_df(
        df, tuple(controls), "x", "y"
    )
    assert isinstance(df_lazy, nw.LazyFrame)
    assert numeric_controls == expected[0]
    assert categorical_controls == expected[1]
    # DuckDB, Dask, and PySpark inputs are detected as lazy by narwhals
    if df_type in ("duckdb", "dask", "pyspark"):
        assert is_lazy
    else:
        assert not is_lazy


@pytest.mark.parametrize("df_type", DF_TYPE_PARAMS)
def test_constant_categorical_falls_through_to_the_dummy_path(df_type):
    """A constant categorical is never absorbed, so it reaches the dummy builder.

    It carries no information either way -- the builder drops it for having a single
    level -- but this pins that ``select_absorbed`` declines it rather than demeaning
    against one degenerate group.
    """
    df_pd = pd.DataFrame({"x": [0, 1, 2], "cat": ["a", "a", "a"]})
    df_native = convert_to_backend(df_pd, df_type)
    df = nw.from_native(df_native).lazy()
    _, features, absorbed = add_regression_features(
        df, numeric_controls=(), categorical_controls=("cat",)
    )
    assert absorbed == ()
    assert features == ()


@pytest.mark.quick
@pytest.mark.parametrize("df_type", DF_TYPE_PARAMS)
def test_every_categorical_is_absorbed(df_type):
    """All categorical controls are absorbed, highest cardinality first."""
    df_pd = pd.DataFrame(
        {
            "x": [0, 1, 2, 3, 4, 5],
            "cat_hi": ["a", "b", "c", "d", "a", "b"],
            "cat_lo": ["p", "q", "p", "q", "p", "q"],
        }
    )
    df_native = convert_to_backend(df_pd, df_type)
    df = nw.from_native(df_native).lazy()
    df_augmented, features, absorbed = add_regression_features(
        df, numeric_controls=(), categorical_controls=("cat_hi", "cat_lo")
    )
    collected = df_augmented.collect()
    dummy_cols = [c for c in collected.columns if c.startswith("__ctrl")]

    assert absorbed == ("cat_hi", "cat_lo"), "both absorbed, by descending cardinality"
    assert not dummy_cols, "absorbed columns must not reach the dummy builder"
    assert features == ()


@pytest.mark.parametrize(
    "x, cat, message",
    [
        ([1.0, 2.0], [None, None], "No usable values in column 'cat'"),
        ([None, 2.0], ["a", None], "No usable rows remain"),
        ([1.0, 2.0], ["a", "b"], None),
    ],
    ids=["all-null-control", "no-complete-rows", "valid-data"],
)
def test_feature_builder_failure_gets_empty_input_diagnostic(
    monkeypatch, x, cat, message
):
    """Report empty data when a backend fails early, but preserve other errors."""
    pl = pytest.importorskip("polars")

    frame = pl.DataFrame({"x": x, "y": [2.0, 3.0], "cat": cat}).lazy()
    error = pl.exceptions.InvalidOperationError("cannot build regression features")

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(core, "add_regression_features", fail)
    if message is None:
        with pytest.raises(pl.exceptions.InvalidOperationError) as caught:
            binscatter(frame, "x", "y", controls=["cat"], num_bins=5)
        assert caught.value is error
    else:
        with pytest.raises(ValueError, match=message) as caught:
            binscatter(frame, "x", "y", controls=["cat"], num_bins=5)
        assert caught.value.__cause__ is error
