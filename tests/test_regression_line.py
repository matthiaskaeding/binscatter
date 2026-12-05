"""Public contract for the optional, global regression overlay."""

import numpy as np
import pandas as pd
import pytest

from binscatter import binscatter
from binscatter.core import _build_prediction_grid


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_regression_line_matches_legacy_keyword_and_raw_regression(degree):
    x = np.linspace(-2.0, 2.0, 100)
    z = np.sin(np.arange(x.size)) + 1.0
    y = 2.0 + x + x**2 + 0.1 * x**3 + 0.9 * z
    data = pd.DataFrame({"x": x, "y": y, "z": z})
    options = {"controls": ["z"], "num_bins": 4}

    figure = binscatter(data, "x", "y", regression_line=degree, **options)
    legacy_figure = binscatter(data, "x", "y", poly_line=degree, **options)
    plain_figure = binscatter(data, "x", "y", **options)
    dots, line = figure.data
    _, legacy_line = legacy_figure.data
    np.testing.assert_array_equal(line.x, legacy_line.x)
    np.testing.assert_allclose(line.y, legacy_line.y)
    np.testing.assert_array_equal(dots.x, plain_figure.data[0].x)
    np.testing.assert_allclose(dots.y, plain_figure.data[0].y)

    # Predict from a separate raw-row OLS fit, at the same grid and average z.
    grid = np.asarray(line.x)
    design = np.column_stack(
        [np.ones(x.size), *(x**i for i in range(1, degree + 1)), z]
    )
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    expected = np.polynomial.polynomial.polyval(grid, coef[:-1]) + coef[-1] * z.mean()
    np.testing.assert_allclose(line.y, expected, rtol=1e-10, atol=1e-10)


def test_exact_quadratic_fit_need_not_interpolate_bin_dots():
    x = np.linspace(-2.0, 2.0, 100)
    data = pd.DataFrame({"x": x, "y": x**2})

    dots, line = binscatter(data, "x", "y", num_bins=4, regression_line=2).data
    np.testing.assert_allclose(line.y, np.square(line.x), atol=1e-10)
    # E[x²] = E[x]² + Var(x); only the dots include within-bin variance.
    gap = np.asarray(dots.y) - np.square(dots.x)
    assert np.all(gap > 0.05)


def test_regression_line_rejects_both_keywords():
    data = pd.DataFrame({"x": [0.0, 1.0, 2.0], "y": [2.0, 1.0, 0.0]})
    with pytest.raises(TypeError, match="either regression_line or poly_line"):
        binscatter(data, "x", "y", num_bins=2, regression_line=1, poly_line=1)


@pytest.mark.parametrize("keyword", ["regression_line", "poly_line"])
@pytest.mark.parametrize(
    ("degree", "error"),
    [
        (True, TypeError),
        (False, TypeError),
        (1.0, TypeError),
        ("1", TypeError),
        (0, ValueError),
        (4, ValueError),
    ],
)
def test_regression_line_validates_degree(keyword, degree, error):
    data = pd.DataFrame({"x": [0.0, 1.0, 2.0], "y": [2.0, 1.0, 0.0]})
    with pytest.raises(error, match=f"^{keyword} must be"):
        binscatter(data, "x", "y", num_bins=2, **{keyword: degree})


def test_regression_grid_keeps_nonconstant_ranges_at_large_offsets():
    # A relative tolerance would collapse this two-unit range to one x value.
    offset = 1e10
    grid = _build_prediction_grid(offset - 1.0, offset + 1.0, grid_size=5)
    np.testing.assert_array_equal(grid - offset, [-1.0, -0.5, 0.0, 0.5, 1.0])
