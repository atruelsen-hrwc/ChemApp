"""
chemflow.trends
================

Seasonal Mann-Kendall trend testing, taken from
ChemFlow_Statistics_Clean.py (this logic did not exist in the other two
scripts). Function bodies are unchanged from the original except:

    - type hints and docstrings added
    - the hardcoded `d[date_col].dt.year != 2007` exclusion is now a
      parameter (`exclude_years`) instead of a silent magic number
    - `alpha` is threaded through consistently

Requires the `pymannkendall` package.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd
import pymannkendall as mk
from scipy import stats as scipy_stats

from .stats import DEFAULT_PARAMETERS


def seasonal_mk_by_month(
    df: pd.DataFrame,
    date_col: str = "date",
    value_col: str = "value",
    min_per_month: int = 5,
    alpha: float = 0.05,
    exclude_years: Optional[Iterable[int]] = (2007,),
) -> dict:
    """
    Run a Seasonal (multivariate, Hirsch 1982) Mann-Kendall test on one
    site/parameter, treating month as the "season" block.

    Returns a dict with keys: trend, p, tau, slope, intercept, note.
    `trend` is None and the rest NaN if there isn't enough data.
    """
    d = df[[date_col, value_col]].copy()
    d[date_col] = pd.to_datetime(d[date_col])

    if exclude_years:
        d = d[~d[date_col].dt.year.isin(exclude_years)]

    d = d.dropna(subset=[date_col, value_col]).sort_values(date_col)
    d["month"] = d[date_col].dt.month

    # Keep only months with enough repeated observations across years
    counts = d.groupby("month")[value_col].count()
    keep_months = counts[counts >= min_per_month].index.tolist()

    if len(keep_months) < 2:
        return {
            "trend": None, "p": np.nan, "tau": np.nan, "slope": np.nan,
            "intercept": np.nan,
            "note": f"Not enough months with >= {min_per_month} observations",
        }

    d = d[d["month"].isin(keep_months)]
    d["year"] = d[date_col].dt.year

    aggfunc = scipy_stats.gmean if value_col == "ecol" else "median"
    pivot = d.pivot_table(index="year", columns="month", values=value_col, aggfunc=aggfunc)
    pivot = pivot[keep_months]

    res = mk.multivariate_test(pivot.values, alpha=alpha)

    return {
        "trend": res.trend, "p": float(res.p), "tau": float(res.Tau),
        "slope": float(res.slope), "intercept": float(res.intercept),
        "note": f"Months used: {keep_months}",
    }


def run_mk_for_all_sites(
    cnf_dict: dict[str, pd.DataFrame],
    sites: Iterable[str],
    parameters: Optional[Iterable[str]] = None,
    date_col: str = "date1",
    min_per_month: int = 5,
    alpha: float = 0.05,
) -> dict[str, pd.DataFrame]:
    """
    Run seasonal_mk_by_month() for every site x parameter combination.

    Returns
    -------
    dict[str, pd.DataFrame]
        {parameter: DataFrame} where each DataFrame has rows
        ['trend', 'p', 'tau', 'slope', 'intercept', 'note'] and one
        column per site.
    """
    parameters = list(parameters) if parameters is not None else DEFAULT_PARAMETERS
    sites = list(sites)

    mk_results = {
        par: pd.DataFrame(index=["trend", "p", "tau", "slope", "intercept", "note"])
        for par in parameters
    }

    for site in sites:
        if site not in cnf_dict:
            continue
        for par in parameters:
            if par not in cnf_dict[site].columns:
                continue
            result = seasonal_mk_by_month(
                cnf_dict[site], date_col=date_col, value_col=par,
                min_per_month=min_per_month, alpha=alpha,
            )
            result_series = pd.Series(result, name=site)
            mk_results[par] = mk_results[par].merge(
                result_series.to_frame(), left_index=True, right_index=True
            )

    return mk_results
