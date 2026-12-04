"""
chemflow.stats
==============

Summary-statistics builders, generalized from the (nearly identical)
blocks duplicated across all three original scripts:

    par_stats           -> compute_par_stats()
    yearly_stats         -> compute_yearly_stats()
    all_yearly_stats      -> compute_all_yearly_stats()
    five_stats            -> compute_five_year_stats()
    ecoli_geo / ecoli_5    -> ecoli_geomean_by_year() / ecoli_five_year_geomean()
    watershed aggregation  -> aggregate_by_watershed()

Added from ChemFlow_ChemData_Analysis_ADW.py (a fourth script found to
contain logic not present in the original three -- see project README):

    fivten_stats / ecoli_5_10  -> compute_decadal_comparison_stats()
    Detroit_stats / Ecore_stats /
      Invest_stats               -> describe_group()

Default reference parameter list
---------------------------------
The three original scripts didn't even agree on the parameter list:
    ChemData_Analysis.py:  no 'PO4'
    Statistics_Clean.py:   includes 'PO4'
DEFAULT_PARAMETERS below follows Statistics_Clean.py (the more complete,
more recently edited list). Pass an explicit `parameters` list to any
function here to override it.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

DEFAULT_PARAMETERS = [
    "temp", "dissolvedoxygen", "SpCond", "tds", "ph", "TP", "PO4",
    "TSS", "ecol", "NO2", "NO3", "TC", "Cl", "SO4",
]


def compute_par_stats(
    cnf_dict: dict[str, pd.DataFrame],
    sites: Iterable[str],
    parameters: Optional[Iterable[str]] = None,
) -> dict[str, pd.DataFrame]:
    """
    Per-parameter table of describe() stats across the given sites.

    Returns
    -------
    dict[str, pd.DataFrame]
        One DataFrame per parameter; columns are sites, rows are the
        standard pandas .describe() index (count, mean, std, min,
        25%, 50%, 75%, max).
    """
    parameters = list(parameters) if parameters is not None else DEFAULT_PARAMETERS
    sites = list(sites)

    par_stats = {p: pd.DataFrame() for p in parameters}
    for par in parameters:
        for site in sites:
            if site not in cnf_dict or par not in cnf_dict[site].columns:
                continue
            par_stats[par][site] = cnf_dict[site][[par]].describe()[par]
    return par_stats


def compute_yearly_stats(
    cnf_dict: dict[str, pd.DataFrame],
    sites: Iterable[str],
    parameters: Optional[Iterable[str]] = None,
    date_col: str = "date1",
) -> dict[str, dict[str, pd.DataFrame]]:
    """
    Nested {parameter: {site: describe()-by-year DataFrame}}.
    """
    parameters = list(parameters) if parameters is not None else DEFAULT_PARAMETERS
    sites = list(sites)

    yearly_stats = {p: {} for p in parameters}
    for par in parameters:
        for site in sites:
            if site not in cnf_dict or par not in cnf_dict[site].columns:
                continue
            df = cnf_dict[site]
            yearly_stats[par][site] = df[[par]].groupby(df[date_col].dt.year).describe()
    return yearly_stats


def compute_all_yearly_stats(
    df: pd.DataFrame,
    parameters: Optional[Iterable[str]] = None,
    date_col: str = "date1",
) -> dict[str, pd.DataFrame]:
    """
    Combined (all-site) describe()-by-year table for each parameter.
    """
    parameters = list(parameters) if parameters is not None else DEFAULT_PARAMETERS
    return {
        p: df[p].groupby(df[date_col].dt.year).describe()
        for p in parameters
        if p in df.columns
    }


def compute_five_year_stats(
    cnf_dict: dict[str, pd.DataFrame],
    sites: Iterable[str],
    parameters: Optional[Iterable[str]] = None,
    this_year: Optional[int] = None,
    years_back: int = 4,
) -> dict[str, dict[str, pd.Series]]:
    """
    Trailing-window (default: last 5 years, i.e. this_year - 4 .. this_year)
    describe() stats per parameter/site.

    Parameters
    ----------
    this_year : int, optional
        Defaults to the current calendar year if not given (the
        original scripts hardcoded this to 2025 -- pass it explicitly
        from the app's year input to avoid re-hardcoding).
    years_back : int, default 4
        Number of years prior to this_year to include, so the default
        window spans 5 calendar years inclusive.
    """
    import datetime as dt

    parameters = list(parameters) if parameters is not None else DEFAULT_PARAMETERS
    sites = list(sites)
    this_year = this_year if this_year is not None else dt.date.today().year
    year_start = this_year - years_back

    five_stats = {p: {} for p in parameters}
    for par in parameters:
        for site in sites:
            if site not in cnf_dict or par not in cnf_dict[site].columns:
                continue
            df = cnf_dict[site]
            mask = (df["Year"] >= year_start) & (df["Year"] <= this_year)
            five_stats[par][site] = df.loc[mask, par].describe()
    return five_stats


def ecoli_geomean_by_year(
    cnf_dict: dict[str, pd.DataFrame],
    sites: Iterable[str],
    date_col: str = "date1",
    ecoli_col: str = "ecol",
) -> dict[str, pd.Series]:
    """Per-site, per-year E. coli geometric mean."""
    out = {}
    for site in sites:
        if site not in cnf_dict or ecoli_col not in cnf_dict[site].columns:
            continue
        df = cnf_dict[site]
        valid = df[ecoli_col] > 0
        out[site] = (
            df.loc[valid, ecoli_col]
            .groupby(df.loc[valid, date_col].dt.year)
            .apply(lambda x: scipy_stats.gmean(x.dropna()))
        )
    return out


def ecoli_five_year_geomean(
    cnf_dict: dict[str, pd.DataFrame],
    sites: Iterable[str],
    this_year: Optional[int] = None,
    years_back: int = 4,
    ecoli_col: str = "ecol",
) -> dict[str, float]:
    """Per-site trailing-window E. coli geometric mean."""
    import datetime as dt

    this_year = this_year if this_year is not None else dt.date.today().year
    year_start = this_year - years_back

    out = {}
    for site in sites:
        if site not in cnf_dict or ecoli_col not in cnf_dict[site].columns:
            continue
        df = cnf_dict[site]
        mask = (df["Year"] >= year_start) & (df["Year"] <= this_year)
        vals = df.loc[mask, ecoli_col].dropna()
        vals = vals[vals > 0]
        out[site] = scipy_stats.gmean(vals) if len(vals) else np.nan
    return out


def aggregate_by_watershed(
    cnf_dict: dict[str, pd.DataFrame],
    site_to_watershed: dict[str, str],
    parameters: Optional[Iterable[str]] = None,
    date_col: str = "date1",
    ecoli_col: str = "ecol",
) -> tuple[pd.DataFrame, dict[str, dict[str, pd.DataFrame]], pd.DataFrame]:
    """
    Roll monitoring-site data up to watershed level.

    Parameters
    ----------
    site_to_watershed : dict[str, str]
        Mapping built interactively in the Streamlit app (replaces the
        console input() loop in the original Statistics_Clean.py).

    Returns
    -------
    all_data : pd.DataFrame
        Combined data for all mapped sites, with a 'watershed' column added.
    yearly_watershed_stats : dict[str, dict[str, pd.DataFrame]]
        {parameter: {watershed: describe()-by-year DataFrame}}
    yearly_shed_ecol_geomean : pd.DataFrame
        Long-format table of per-watershed, per-year E. coli geomeans.
    """
    parameters = list(parameters) if parameters is not None else DEFAULT_PARAMETERS

    dfs = []
    for site, watershed in site_to_watershed.items():
        if site not in cnf_dict:
            continue
        tmp = cnf_dict[site].copy()
        tmp["watershed"] = watershed
        dfs.append(tmp)

    if not dfs:
        return pd.DataFrame(), {}, pd.DataFrame()

    all_data = pd.concat(dfs, ignore_index=True)
    watersheds = all_data["watershed"].unique()
    all_sheds = {shed: all_data[all_data["watershed"] == shed] for shed in watersheds}

    yearly_watershed_stats = {p: {} for p in parameters}
    for par in parameters:
        for shed in watersheds:
            if par not in all_sheds[shed].columns:
                continue
            df = all_sheds[shed]
            yearly_watershed_stats[par][shed] = df[par].groupby(df[date_col].dt.year).describe()

    geomean_rows = []
    for shed in watersheds:
        df = all_sheds[shed]
        if ecoli_col not in df.columns:
            continue
        valid = df[ecoli_col] > 0
        gm = (
            df.loc[valid]
            .groupby(df.loc[valid, date_col].dt.year)[ecoli_col]
            .apply(scipy_stats.gmean)
            .reset_index()
        )
        gm["watershed"] = shed
        geomean_rows.append(gm)

    yearly_shed_ecol_geomean = (
        pd.concat(geomean_rows, ignore_index=True) if geomean_rows else pd.DataFrame()
    )

    return all_data, yearly_watershed_stats, yearly_shed_ecol_geomean


# ---------------------------------------------------------------------------
# Added from ChemFlow_ChemData_Analysis_ADW.py
# ---------------------------------------------------------------------------
def compute_decadal_comparison_stats(
    cnf_dict: dict[str, pd.DataFrame],
    sites: Iterable[str],
    parameters: Optional[Iterable[str]] = None,
    this_year: Optional[int] = None,
    recent_years_back: int = 4,
    prior_years_back: int = 9,
    ecoli_col: str = "ecol",
) -> dict:
    """
    Compare a recent trailing window against the prior decade's window,
    e.g. the last 5 years (this_year-4..this_year) vs. the 5 years
    before that (this_year-9..this_year-5). Ported from the
    `five_stats`/`fivten_stats` and `ecoli_5`/`ecoli_5_10` variables in
    ChemFlow_ChemData_Analysis_ADW.py, which computed this alongside
    (but separately from) the standard compute_five_year_stats() /
    ecoli_five_year_geomean() window used elsewhere -- useful for
    "is this site trending better or worse than a decade ago" checks
    that a single trailing window can't answer.

    Returns
    -------
    dict with keys:
        'recent': {parameter: {site: describe() Series}}   (recent_years_back window)
        'prior':   {parameter: {site: describe() Series}}   (prior_years_back window)
        'ecoli_recent': {site: float}   (recent-window E. coli geomean)
        'ecoli_prior':   {site: float}   (prior-window E. coli geomean)
    """
    import datetime as dt

    parameters = list(parameters) if parameters is not None else DEFAULT_PARAMETERS
    sites = list(sites)
    this_year = this_year if this_year is not None else dt.date.today().year

    recent_start = this_year - recent_years_back
    prior_start = this_year - prior_years_back

    recent_stats = {p: {} for p in parameters}
    prior_stats = {p: {} for p in parameters}
    ecoli_recent: dict[str, float] = {}
    ecoli_prior: dict[str, float] = {}

    for site in sites:
        if site not in cnf_dict:
            continue
        df = cnf_dict[site]

        recent_mask = (df["Year"] >= recent_start) & (df["Year"] <= this_year)
        prior_mask = (df["Year"] >= prior_start) & (df["Year"] < recent_start)

        for par in parameters:
            if par not in df.columns:
                continue
            recent_stats[par][site] = df.loc[recent_mask, par].describe()
            prior_stats[par][site] = df.loc[prior_mask, par].describe()

        if ecoli_col in df.columns:
            recent_vals = df.loc[recent_mask, ecoli_col].dropna()
            recent_vals = recent_vals[recent_vals > 0]
            ecoli_recent[site] = scipy_stats.gmean(recent_vals) if len(recent_vals) else np.nan

            prior_vals = df.loc[prior_mask, ecoli_col].dropna()
            prior_vals = prior_vals[prior_vals > 0]
            ecoli_prior[site] = scipy_stats.gmean(prior_vals) if len(prior_vals) else np.nan

    return {
        "recent": recent_stats,
        "prior": prior_stats,
        "ecoli_recent": ecoli_recent,
        "ecoli_prior": ecoli_prior,
    }


def describe_group(
    cnf: pd.DataFrame,
    sites: Iterable[str],
    parameters: Optional[Iterable[str]] = None,
    site_col: str = "siteid1",
) -> pd.DataFrame:
    """
    Combined describe() across a *group* of sites treated as one pool
    of samples, rather than one column per site.

    Ported from the ad hoc `Detroit_stats`, `Ecore_stats`, and
    `Invest_stats` variables in ChemFlow_ChemData_Analysis_ADW.py
    (each was `CnF[CnF['siteid1'].isin(some_site_list)][parameter].describe()`),
    generalized to take any site list -- e.g. a sub-watershed group, or
    a single investigative site.

    This differs from compute_par_stats(), which keeps each site as
    its own column; describe_group() pools all matching rows together
    first. Use this for "how does this whole sub-watershed look as a
    unit" questions, and compute_par_stats() for "how do sites within
    a group compare to each other".
    """
    parameters = list(parameters) if parameters is not None else DEFAULT_PARAMETERS
    subset = cnf[cnf[site_col].isin(list(sites))]
    available = [p for p in parameters if p in subset.columns]
    return subset[available].describe()

def compute_window_stats(
    cnf_dict: dict[str, pd.DataFrame],
    sites: Iterable[str],
    parameters: Optional[Iterable[str]] = None,
    this_year: Optional[int] = None,
    years_back: Optional[int] = 4,
) -> dict[str, dict[str, pd.Series]]:
    """
    Compute summary statistics over a specified trailing window or full historical record.
    
    years_back:
        - 0: 1-year window (this_year)
        - 4: 5-year window (this_year - 4 .. this_year)
        - None: Entire data record
    """
    import datetime as dt

    parameters = list(parameters) if parameters is not None else DEFAULT_PARAMETERS
    sites = list(sites)
    this_year = this_year if this_year is not None else dt.date.today().year

    window_stats = {p: {} for p in parameters}
    for par in parameters:
        for site in sites:
            if site not in cnf_dict or par not in cnf_dict[site].columns:
                continue
            df = cnf_dict[site]
            if years_back is None:
                mask = pd.Series(True, index=df.index)
            else:
                year_start = this_year - years_back
                mask = (df["Year"] >= year_start) & (df["Year"] <= this_year)
            
            window_stats[par][site] = df.loc[mask, par].describe()
            
    return window_stats


def ecoli_window_geomean(
    cnf_dict: dict[str, pd.DataFrame],
    sites: Iterable[str],
    this_year: Optional[int] = None,
    years_back: Optional[int] = 4,
    ecoli_col: str = "ecol",
) -> dict[str, float]:
    """Compute E. coli geometric mean over a specified trailing window or full record."""
    import datetime as dt

    this_year = this_year if this_year is not None else dt.date.today().year

    out = {}
    for site in sites:
        if site not in cnf_dict or ecoli_col not in cnf_dict[site].columns:
            continue
        df = cnf_dict[site]
        if years_back is None:
            mask = pd.Series(True, index=df.index)
        else:
            year_start = this_year - years_back
            mask = (df["Year"] >= year_start) & (df["Year"] <= this_year)
            
        vals = df.loc[mask, ecoli_col].dropna()
        vals = vals[vals > 0]
        out[site] = scipy_stats.gmean(vals) if len(vals) else np.nan
    return out