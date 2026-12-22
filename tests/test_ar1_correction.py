"""Regression tests for SPI-Tool's daily AR(1) calibration and simulation."""

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose

from spi_tool.core.regression import (
    RegressionConfig,
    RegressionFitResult,
    generate_regression_samples,
    linear_regression,
    prepare_regression_dataframe,
    run_regression_analysis,
)


def test_forward_fit_in_levels_and_logs():
    # Different endpoints make reversing the regression detectably wrong.
    values = np.array([8, 10, 9, 12, 13, 18, 9, 4, 5], dtype=float)
    dates = pd.date_range("2025-01-01", periods=len(values), name="date")
    data = pd.DataFrame({"load": values}, index=dates)
    for kind, series in [("normal", values), ("lognormal", np.log(values))]:
        result = run_regression_analysis(data, RegressionConfig(regression_kind=kind))
        x, y = series[:-1], series[1:]
        assert_allclose(result.fit_result.grouped_pairs["all"], (x, y))
        design = np.column_stack([np.ones_like(x), x])
        a, b = np.linalg.lstsq(design, y, rcond=None)[0]
        sigma = np.sqrt(np.sum((y - a - b * x) ** 2) / (len(y) - 2))
        mu = a / (1 - b)
        row = result.prediction_df.loc["all"]
        assert_allclose([row.intercept, row.slope, row.steyx], [a, b, sigma])
        assert_allclose([row.mean_reversion, row.long_run_mean], [1 - b, mu])
        assert_allclose(row.volatility, 100 * sigma / abs(mu))


def test_zero_mean_has_undefined_relative_volatility():
    x = np.arange(-2.0, 3.0)
    y = np.array([-1.0, 0.0, 0.0, 0.0, 1.0])
    row = linear_regression(x, y)
    assert row["long_run_mean"] == 0.0
    assert row["steyx"] > 0
    assert np.isnan(row["volatility"])


def test_nonstationary_fit_has_no_stationary_mean():
    x = np.arange(-2.0, 3.0)
    for b in (-1.25, -1.0, 1.0, 1.25):
        row = linear_regression(x, 5 + b * x)
        assert_allclose(row["mean_reversion"], 1 - b)
        assert np.isnan(row["long_run_mean"])
        assert np.isnan(row["volatility"])


def test_calendar_key_matches_at_fit_and_simulation_boundaries():
    # Friday Jan 31 -> Saturday Feb 1 changes both calendar categories.
    dates = pd.date_range("2025-01-30", "2025-02-03", name="date")
    data = pd.DataFrame({"load": [9.0, 10.0, 13.0, 15.0, 12.0]}, index=dates)
    train = data.iloc[:2]
    # Deterministic coefficients reveal the selected group directly.
    levels = {"Weekday-Jan": 11.0, "Weekend-Feb": 22.0, "Weekday-Feb": 33.0}
    params = {
        key: {"intercept": level, "slope": 0.0, "steyx": 0.0}
        for key, level in levels.items()
    }
    fit = RegressionFitResult(
        pd.DataFrame.from_dict(params, orient="index"), {}, params
    )
    for options, expected in [
        ({}, ["Weekend-Feb", "Weekend-Feb", "Weekday-Feb"]),
        ({"shift": True}, ["Weekday-Jan", "Weekend-Feb", "Weekend-Feb"]),
    ]:
        kwargs = dict(use_day_type=True, use_month=True, **options)
        observed = prepare_regression_dataframe(data, **kwargs)
        assert observed.loc[dates[2] :, "parameter_index"].tolist() == expected
        output, _ = generate_regression_samples(
            train,
            prepare_regression_dataframe(train, **kwargs),
            fit,
            config=RegressionConfig(n_samples=1, end_date=dates[-1], **kwargs),
        )
        assert_allclose(output["sample_1"], [10.0] + [levels[k] for k in expected])
