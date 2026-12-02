"""Les mesures de faits stylisés doivent donner ~0 sur une vraie loi normale."""

import numpy as np
import pandas as pd

from qsl.stylized import (
    autocorrelation,
    excess_kurtosis,
    extreme_days,
    skewness,
    student_reference_density,
)

rng = np.random.default_rng(0)
NORMAL = pd.Series(rng.normal(0, 0.01, 200_000))


def test_normal_sample_has_no_skew_nor_fat_tails():
    assert abs(skewness(NORMAL)) < 0.02
    assert abs(excess_kurtosis(NORMAL)) < 0.05


def test_student_sample_has_fat_tails():
    # Loi de Student à 4 degrés de liberté : queues épaisses connues.
    student = pd.Series(rng.standard_t(4, 200_000))
    assert excess_kurtosis(student) > 2


def test_extreme_days_match_normal_expectation():
    observed, expected = extreme_days(NORMAL, k=3)
    assert abs(observed - expected) < 4 * np.sqrt(expected)  # écart compatible avec le hasard


def test_independent_draws_have_no_autocorrelation():
    acf = autocorrelation(NORMAL, max_lag=10)
    assert (acf.abs() < 0.01).all()


def test_student_reference_density_is_a_density_with_the_data_iqr():
    z = pd.Series(rng.standard_t(3, 50_000))
    grid = np.linspace(-2000, 2000, 2_000_001)
    for alpha in (1, 2, 3, 4, np.inf):
        density = student_reference_density(z, alpha, grid)
        assert abs(np.trapezoid(density, grid) - 1) < 1e-3  # aire totale = 1
        # La médiane est à 0 et le 3e quartile de la courbe est celui des données.
        q3 = grid[np.searchsorted(np.cumsum(density) * (grid[1] - grid[0]), 0.75)]
        data_q3 = (z.quantile(0.75) - z.quantile(0.25)) / 2
        assert abs(q3 - data_q3) < 0.01
