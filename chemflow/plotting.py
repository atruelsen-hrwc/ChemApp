"""
chemflow.plotting
==================

Generalized plotting functions replacing the ~15 near-duplicated
boxplot/regression blocks scattered across all three original scripts
(MH01-vs-MH11 panels, tributary comparisons, YSI panels, sediment-P
regressions, etc. were each copy-pasted per site with only labels
changed).

None of these functions call plt.show() or savefig() -- they return
(fig, ax) so the caller (the Streamlit app, via chemflow.export) decides
whether to display it with st.pyplot(), save it with fig.savefig(), or
both.

Reference/limit lines
----------------------
Regulatory / target reference lines used repeatedly in the original
scripts are centralized in PARAMETER_LIMITS so they're defined once
instead of retyped in every plot block.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterable, Iterator, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm

# {parameter: [(value, linestyle, color, label), ...]}
# TP: 0.03 mg/L target; TSS: 80 mg/L target; ecol: 300 (full body contact)
# and 1000 (partial body contact) MPN/100mL standards; NO3: 1 mg/L target.
PARAMETER_LIMITS: dict[str, list[tuple[float, str, str, str]]] = {
    "TP": [(0.03, "--", "firebrick", "0.03 mg/L target")],
    "TSS": [(80, "--", "firebrick", "80 mg/L target")],
    "ecol": [
        (300, ":", "orange", "Full Body Contact Standard"),
        (1000, "--", "firebrick", "Partial Body Contact Standard"),
    ],
    "NO3": [(1, "--", "red", "1 mg/L target")],
}

PARAMETER_LABELS: dict[str, str] = {
    "TP": "TP [mg/L]",
    "TSS": "TSS [mg/L]",
    "ecol": "E. coli [MPN/100mL]",
    "NO3": "Nitrate [mg/L]",
    "temp": "Temperature [C]",
    "ph": "pH",
    "dissolvedoxygen": "Dissolved Oxygen [mg/L]",
    "cond": "Conductivity [uS/cm]",
}

LOG_SCALE_PARAMETERS = {"ecol"}


# ---------------------------------------------------------------------------
# Selectable plot styles
# ---------------------------------------------------------------------------
# {display label: matplotlib style name}. A value of None means "leave
# matplotlib's rcParams alone", i.e. the look the app had before style
# selection was added -- so the existing appearance is always one of the
# options. Styles not present in the installed matplotlib are filtered out
# by available_plot_styles() rather than raising.
DEFAULT_STYLE_LABEL = "Default"
PLOT_STYLES: dict[str, Optional[str]] = {
    DEFAULT_STYLE_LABEL: None,
    "Seaborn - white grid": "seaborn-v0_8-whitegrid",
    "Seaborn - dark grid": "seaborn-v0_8-darkgrid",
    "Seaborn - ticks": "seaborn-v0_8-ticks",
    "ggplot": "ggplot",
    "Bayesian Methods (bmh)": "bmh",
    "FiveThirtyEight": "fivethirtyeight",
    "Colorblind-friendly": "tableau-colorblind10",
    "Grayscale": "grayscale",
    "Classic matplotlib": "classic",
    "Dark background": "dark_background",
}


def available_plot_styles() -> list[str]:
    """Display labels of the styles usable with the installed matplotlib."""
    return [
        label for label, name in PLOT_STYLES.items()
        if name is None or name in plt.style.available
    ]


@contextmanager
def plot_style_context(label: str = DEFAULT_STYLE_LABEL) -> Iterator[None]:
    """
    Apply a named plot style only for the duration of the `with` block.

    Uses plt.style.context() so rcParams are restored afterward, even if
    plotting raises -- important in Streamlit, where rcParams are process-
    global and a style left behind would bleed into every later rerun.
    Create AND render/save the figure inside the block.
    """
    name = PLOT_STYLES.get(label)
    if name is None or name not in plt.style.available:
        yield
        return
    with plt.style.context(name):
        yield


def _add_limit_lines(ax, par: str, x_values) -> None:
    limits = PARAMETER_LIMITS.get(par)
    if not limits:
        return
    for value, linestyle, color, _label in limits:
        ax.plot(
            x_values, np.repeat(value, len(x_values)),
            linestyle=linestyle, linewidth=2.5, color=color,
        )


def _ensure_fig_width(fig, n_categories: int, per_category: float = 0.45, min_width: float = 6.4) -> None:
    """
    Widen a figure so rotated x-tick labels have room to breathe,
    scaling with the number of x-axis categories rather than relying on
    matplotlib's default (6.4in) regardless of how many boxes/bars are
    on the axis. Also calls tight_layout() so labels aren't clipped.

    This matters in Streamlit specifically: a figure that looks fine at
    matplotlib's default rendering size can still get compressed when
    st.pyplot() renders it into a narrower column/tab than the figure
    was designed for, re-introducing overlap that looked fixed in a
    standalone test.

    IMPORTANT: call this AFTER setting any fig.suptitle()/fig-level
    title, not before. tight_layout() only reserves space for titles
    that already exist at the time it's called -- calling it first and
    adding fig.suptitle() afterward (a real bug found during testing)
    lays the subplots out with zero top margin, so the title then
    overlaps the top panel. The `rect` top margin below is a second
    line of defense in case a caller gets that order wrong again, but
    it's not a substitute for the correct call order.
    """
    current_w, current_h = fig.get_size_inches()
    target_w = max(min_width, n_categories * per_category)
    if target_w > current_w:
        fig.set_size_inches(target_w, current_h)
    fig.tight_layout(rect=[0, 0, 1, 0.95])


def _thin_year_xticks(ax, order, max_labels: int = 12) -> None:
    """
    Rotate and (if there are many years) thin x-axis tick labels so long
    year ranges don't overlap into an unreadable smear.

    Found via testing against a real 22-year CnF database: with every
    year 2003-2024 shown as a full 4-digit label, seaborn's default
    tick placement overlapped labels into unreadable text. Not present
    in the original scripts because they typically hardcoded a
    truncated 2-digit `labels` list sized to whatever date range that
    particular plot happened to cover.
    """
    n = len(order)
    if n > max_labels:
        step = int(np.ceil(n / max_labels))
        ticks = list(range(0, n, step))
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(order[i]) for i in ticks], rotation=45, ha="right")
    else:
        ax.tick_params(axis="x", rotation=45)
        for label in ax.get_xticklabels():
            label.set_ha("right")


def plot_site_boxplot_by_year(
    cnf_dict: dict[str, pd.DataFrame],
    site: str,
    par: str,
    ax: Optional[plt.Axes] = None,
    show_trend: bool = True,
    palette: str = "Blues",
) -> tuple[plt.Figure, plt.Axes]:
    """
    Single site, one parameter, boxplot by year with optional OLS trend
    line and reference/limit lines.

    Replaces the many single-site boxplot blocks (e.g. the MH07/MH09
    TSS comparison, the "current year" per-site boxes, etc.) that were
    previously copy-pasted with only `site`/`par` changed.
    """
    df = cnf_dict[site]
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    if par not in df.columns or df[par].notna().sum() == 0:
        ax.text(
            0.5, 0.5, f"No {PARAMETER_LABELS.get(par, par)} data for {site}",
            ha="center", va="center", transform=ax.transAxes, fontsize=13,
        )
        ax.set_title(site, fontsize=16, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        return fig, ax

    order = np.unique(df["Year"])
    sns.boxplot(
        data=df, x="Year", y=par, order=order, ax=ax, palette=palette,
        showmeans=True,
        meanprops={"marker": "o", "markerfacecolor": "white", "markeredgecolor": "black"},
        flierprops={"marker": "x"},
    )

    if par in LOG_SCALE_PARAMETERS:
        ax.set_yscale("log")

    ax.set_xlabel(None)
    ax.set_ylabel(PARAMETER_LABELS.get(par, par), fontsize=14)
    ax.tick_params(axis="both", which="major", labelsize=12)
    ax.set_title(site, fontsize=16, fontweight="bold")
    _thin_year_xticks(ax, order)
    _ensure_fig_width(fig, min(len(order), 12))

    _add_limit_lines(ax, par, range(len(order)))

    if show_trend:
        yearly_mean = df.groupby("Year")[par].mean().replace([np.inf, -np.inf], np.nan).dropna()
        if len(yearly_mean) >= 2:
            x = np.array(sorted(yearly_mean.index))
            x_design = sm.add_constant(x)
            model_result = sm.OLS(yearly_mean.reindex(x), x_design, missing="drop").fit()
            fitted = model_result.fittedvalues
            x_positions = [list(order).index(year) for year in x if year in order]
            if len(x_positions) == len(fitted):
                ax.plot(x_positions, fitted, color="black", linewidth=3, linestyle="dashdot")

    return fig, ax


def plot_site_comparison_boxplot(
    cnf_dict: dict[str, pd.DataFrame],
    sites: Iterable[str],
    par: str,
    palette: str = "Oranges",
) -> tuple[plt.Figure, list[plt.Axes]]:
    """
    Stacked boxplots comparing 2+ sites for one parameter over years,
    sharing an x/y axis. Replaces the MH01-vs-MH11 and similar
    site-comparison blocks.
    """
    sites = list(sites)
    fig, axes = plt.subplots(len(sites), 1, sharex="all", sharey=True)
    if len(sites) == 1:
        axes = [axes]

    all_years = sorted(set().union(*[set(cnf_dict[s]["Year"]) for s in sites if s in cnf_dict]))

    for ax, site in zip(axes, sites):
        if site not in cnf_dict:
            ax.text(0.5, 0.5, f"No data for {site}", ha="center", va="center", transform=ax.transAxes)
            continue
        df = cnf_dict[site]
        if par not in df.columns or df[par].notna().sum() == 0:
            ax.text(
                0.5, 0.5, f"No {PARAMETER_LABELS.get(par, par)} data for {site}",
                ha="center", va="center", transform=ax.transAxes, fontsize=12,
            )
            ax.text(0.02, 0.9, site, transform=ax.transAxes, fontweight="bold", fontsize=14)
            continue
        sns.boxplot(
            data=df, x="Year", y=par, order=all_years, ax=ax, palette=palette,
            showmeans=True,
            meanprops={"marker": "o", "markerfacecolor": "white", "markeredgecolor": "black"},
            flierprops={"marker": "x"},
        )
        if par in LOG_SCALE_PARAMETERS:
            ax.set_yscale("log")
        ax.set_xlabel(None)
        ax.set_ylabel(None)
        ax.tick_params(axis="both", which="major", labelsize=12)
        ax.text(0.02, 0.9, site, transform=ax.transAxes, fontweight="bold", fontsize=14)
        _add_limit_lines(ax, par, range(len(all_years)))

    _thin_year_xticks(axes[-1], all_years)
    fig.suptitle(f"{PARAMETER_LABELS.get(par, par)} by site")
    # A separate ax.set_ylabel() per stacked panel doesn't work here: at
    # fontsize 14, a label like "E. coli [MPN/100mL]" rotated 90deg is
    # taller than a single compact subplot row, so it spills into the
    # neighboring panel regardless of hspace. One shared label for the
    # whole figure (supylabel) avoids that entirely.
    fig.supylabel(PARAMETER_LABELS.get(par, par), fontsize=14)
    _ensure_fig_width(fig, min(len(all_years), 12))
    # tight_layout's default row spacing is too tight for stacked panels
    # with rotated y-axis labels -- the top and bottom panels' labels
    # were overlapping in the gap between them. Widen it explicitly.
    fig.subplots_adjust(hspace=0.35)
    return fig, axes


def plot_multi_site_boxplot(
    cnf: pd.DataFrame,
    sites: Iterable[str],
    par: str,
    site_col: str = "siteid1",
    site_labels: Optional[dict[str, str]] = None,
    log_scale: Optional[bool] = None,
) -> tuple[plt.Figure, plt.Axes]:
    """
    Single-parameter boxplot across many sites side by side (x-axis =
    site). Replaces the tributary-comparison blocks (Boyden/Mill/Honey/
    etc.) that grouped several sites on one axis.

    Parameters
    ----------
    site_labels : dict[str, str], optional
        Optional {site_id: display_name} mapping for x-tick labels
        (e.g. {"MH02B": "Mill Creek"}). Falls back to raw site IDs.
    """
    sites = list(sites)
    data = cnf[cnf[site_col].isin(sites)]
    fig, ax = plt.subplots()

    if par not in data.columns or data[par].notna().sum() == 0:
        ax.text(
            0.5, 0.5, f"No {PARAMETER_LABELS.get(par, par)} data for the selected sites",
            ha="center", va="center", transform=ax.transAxes, fontsize=13,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        return fig, ax

    sns.boxplot(
        data=data, x=site_col, y=par, order=sites, ax=ax,
        showmeans=True,
        meanprops={"marker": "o", "markerfacecolor": "white", "markeredgecolor": "black"},
        flierprops={"marker": "x"},
    )

    use_log = log_scale if log_scale is not None else (par in LOG_SCALE_PARAMETERS)
    if use_log:
        ax.set_yscale("log")

    ax.xaxis.label.set_visible(False)
    labels = [site_labels.get(s, s) for s in sites] if site_labels else sites
    ax.set_xticks(range(len(sites)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel(PARAMETER_LABELS.get(par, par), fontsize=16)
    ax.tick_params(axis="both", which="major", labelsize=12)

    _add_limit_lines(ax, par, range(len(sites)))
    _ensure_fig_width(fig, len(sites))

    return fig, ax


def plot_sediment_phosphorus(
    cnf_dict: dict[str, pd.DataFrame],
    site: str,
) -> tuple[plt.Figure, plt.Axes, float]:
    """
    TSS vs TP scatter with OLS regression line for one site.
    Returns (fig, ax, r_squared).
    """
    df = cnf_dict[site]
    fig, ax = plt.subplots()
    fig.suptitle(site)

    missing = [c for c in ("TSS", "TP") if c not in df.columns]
    if missing:
        ax.text(
            0.5, 0.5, f"Site '{site}' has no {' / '.join(missing)} data",
            ha="center", va="center", transform=ax.transAxes, fontsize=12,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        return fig, ax, None

    sns.scatterplot(data=df, x="TSS", y="TP", ax=ax)

    valid = df[["TSS", "TP"]].dropna()
    if valid["TSS"].nunique() < 2 or len(valid) < 2:
        # Not enough variation (or not enough paired data) to fit a
        # regression -- e.g. every reading has the same TSS value.
        # sm.add_constant() drops the intercept column when TSS is
        # already constant, which previously crashed the x.iloc[:, 1]
        # lookup below with an IndexError. Skip the line, keep the scatter.
        ax.set_xlabel("TSS [mg/L]")
        ax.set_ylabel("TP [mg/L]")
        ax.text(
            0.5, 0.02, "Not enough variation in TSS to fit a regression line",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=9, style="italic",
        )
        return fig, ax, None

    y = df["TP"]
    x = sm.add_constant(df["TSS"])
    model_result = sm.OLS(y, x, missing="drop").fit()
    r_squared = model_result.rsquared

    fitted = np.array(model_result.fittedvalues)
    line_data = pd.DataFrame({"x": x.iloc[:, 1], "y": y}).dropna()
    line = pd.DataFrame({"x": line_data["x"], "y": fitted[: len(line_data)]})
    sns.lineplot(data=line, x="x", y="y", color="black", linewidth=3, ax=ax)

    ax.set_xlabel("TSS [mg/L]")
    ax.set_ylabel("TP [mg/L]")

    return fig, ax, r_squared


def plot_mk_monthly_trend(
    df: pd.DataFrame,
    date_col: str,
    value_col: str,
    mk_result: dict,
    site_label: Optional[str] = None,
    min_per_month: int = 5,
    exclude_years: Optional[Iterable[int]] = (2007,),
) -> Optional[tuple[plt.Figure, plt.Axes]]:
    """
    Bar chart of monthly (median, or geomean for E. coli) values with
    the Mann-Kendall trend line overlaid if significant.

    This is the plt_mk_by_month() function from
    ChemFlow_Statistics_Clean.py, generalized to take the pre-computed
    mk_result dict (from chemflow.trends.seasonal_mk_by_month) as an
    argument instead of recomputing it internally, and to take an
    explicit site_label instead of reading df['siteid1'].iloc[1].

    FIXED: this used to hardcode `d[date_col].dt.year != 2007`, even
    though trends.py's docstring says that hardcoded exclusion was
    turned into a configurable `exclude_years` parameter there. The two
    copies of the same filter happened to agree by coincidence (both
    defaulted to excluding 2007), but nothing enforced that -- if
    seasonal_mk_by_month() were ever called with a different
    exclude_years, this bar chart would silently keep dropping 2007
    anyway, showing data inconsistent with the trend line it's
    annotating. exclude_years is now a parameter here too, defaulting
    to the same (2007,) so existing behavior is unchanged; callers
    should pass through whatever exclude_years was used to compute
    mk_result.
    """
    from scipy import stats as scipy_stats

    d = df[[date_col, value_col]].copy()
    d[date_col] = pd.to_datetime(d[date_col])
    if exclude_years:
        d = d[~d[date_col].dt.year.isin(exclude_years)]
    d = d.dropna(subset=[date_col, value_col]).sort_values(date_col)
    d["month"] = d[date_col].dt.month

    counts = d.groupby("month")[value_col].count()
    keep_months = counts[counts >= min_per_month].index.tolist()
    if len(keep_months) < 2:
        return None

    d = d[d["month"].isin(keep_months)]
    d["year"] = d[date_col].dt.year

    aggfunc = scipy_stats.gmean if value_col == "ecol" else "median"
    pivot = d.pivot_table(index="year", columns="month", values=value_col, aggfunc=aggfunc)
    pivot = pivot[keep_months]

    flat = pivot.reset_index().melt(id_vars="year", var_name="month", value_name=value_col)
    flat = flat.sort_values(by=["year", "month"])
    flat["Year-Month"] = flat["year"].astype(str) + "-" + flat["month"].astype(str).str.zfill(2)

    x = range(len(flat))
    fig, ax = plt.subplots()
    bars = ax.bar(x, flat[value_col], width=0.8)

    ax.set_title(site_label or "", fontsize=18)
    ax.set_ylabel(PARAMETER_LABELS.get(value_col, value_col), fontsize=16)

    _add_limit_lines(ax, value_col, x)
    if value_col in LOG_SCALE_PARAMETERS:
        ax.set_yscale("log")
    if value_col == "TSS":
        for b in bars:
            b.set_facecolor("grey")
            b.set_edgecolor("dimgrey")
    elif value_col == "ecol":
        for b in bars:
            b.set_facecolor("peru")
            b.set_edgecolor("dimgrey")

    step = max(len(flat) // 10, 1)
    ax.set_xticks(list(x)[::step])
    ax.set_xticklabels(flat["Year-Month"].iloc[::step], rotation=45, ha="right", fontsize=10)

    trend = mk_result.get("trend")
    if trend in ("decreasing", "increasing"):
        arrow = "\u2193 significant decline" if trend == "decreasing" else "\u2191 significant increase"
        ax.annotate(
            arrow, xy=(1, 1), xycoords="axes fraction", xytext=(-5, -5),
            textcoords="offset points", ha="right", va="top", fontsize=13,
        )
        if value_col != "ecol" and mk_result.get("slope") is not None:
            slope = mk_result["slope"] / 6
            new_x = np.arange(1, len(flat) + 1)
            trend_line = mk_result["intercept"] + slope * new_x
            ax.plot(x, trend_line, linestyle="dashdot", linewidth=3, color="k")

    return fig, ax


def plot_corr_heatmap(
    df: pd.DataFrame,
    cols: Optional[Iterable[str]] = None,
    method: str = "spearman",
    min_n: int = 30,
    drop_constant: bool = True,
    annotate: bool = True,
    figsize: tuple[int, int] = (10, 8),
) -> tuple[pd.DataFrame, pd.DataFrame, plt.Figure, plt.Axes]:
    """
    Correlation heatmap across numeric parameters, masking pairs with
    fewer than `min_n` co-observed data points.

    Unchanged in behavior from corr_n_heatmap() in
    ChemFlow_Statistics_Clean.py.

    Returns (corr, n, fig, ax).
    """
    data = df.copy()
    if cols is not None:
        available_cols = [c for c in cols if c in data.columns]
        data = data[available_cols]

    data = data.select_dtypes(include=[np.number])
    if drop_constant:
        nunique = data.nunique(dropna=True)
        data = data.loc[:, nunique > 1]

    if data.shape[1] == 0:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(
            0.5, 0.5, "No usable numeric columns to correlate",
            ha="center", va="center", transform=ax.transAxes, fontsize=13,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        empty = pd.DataFrame()
        return empty, empty, fig, ax

    corr = data.corr(method=method)
    present = data.notna().astype(int)
    n = present.T.dot(present)
    corr_masked = corr.mask(n < min_n)

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(corr_masked.values, vmin=-1, vmax=1, aspect="auto", cmap="seismic")

    labels = corr_masked.columns.tolist()
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(f"{method.title()} correlation")

    if annotate:
        for i in range(corr_masked.shape[0]):
            for j in range(corr_masked.shape[1]):
                val = corr_masked.iat[i, j]
                if pd.notna(val):
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center")

    ax.set_title(f"Correlation heatmap (masked where n < {min_n})")
    fig.tight_layout()

    return corr, n, fig, ax


# ---------------------------------------------------------------------------
# Added from ChemFlow_ChemData_Analysis_ADW.py
# ---------------------------------------------------------------------------
def classify_weather(
    df: pd.DataFrame,
    last24h_col: str = "weather1",
    current_col: str = "weather2",
    keywords: str = "storm|rain|showers",
) -> pd.Series:
    """
    Categorize each sample by whether rain/storm keywords appear in
    the "last 24h" and "current conditions" weather columns.

    Ported from the ADW05-specific block in
    ChemFlow_ChemData_Analysis_ADW.py that built a `Weather` column
    for a TMDL-justification scatter plot; generalized to work on any
    site's DataFrame rather than only 'ADW05'.

    Returns a pd.Series of category labels: 'Rain - last 24h & Rain - current',
    'Rain - last 24h', 'Rain - current', or 'no rain'.
    """
    last24h = df[last24h_col].str.contains(keywords, na=False, case=False)
    current = df[current_col].str.contains(keywords, na=False, case=False)

    conditions = pd.Series("no rain", index=df.index)
    conditions[last24h & current] = "Rain - last 24h & Rain - current"
    conditions[last24h & ~current] = "Rain - last 24h"
    conditions[~last24h & current] = "Rain - current"
    return conditions


def plot_weather_conditioned_scatter(
    cnf_dict: dict[str, pd.DataFrame],
    site: str,
    par: str,
    last24h_col: str = "weather1",
    current_col: str = "weather2",
) -> tuple[plt.Figure, plt.Axes]:
    """
    Scatter of `par` over time at one site, colored/styled by rain
    condition (see classify_weather()). Useful for wet-weather vs.
    dry-weather justification plots -- e.g. the original ADW05 TMDL
    justification plot for TSS and TP.

    Requires the site's DataFrame to have `last24h_col`/`current_col`
    text columns describing weather conditions; raises a clear error
    if they're missing rather than silently producing an empty plot.
    """
    df = cnf_dict[site].copy()
    missing = [c for c in (last24h_col, current_col) if c not in df.columns]
    if missing:
        raise ValueError(
            f"Site '{site}' is missing weather column(s) {missing} needed for "
            "a weather-conditioned scatter plot."
        )

    df["Weather"] = classify_weather(df, last24h_col, current_col)

    fig, ax = plt.subplots()
    sns.scatterplot(data=df, x="date1", y=par, hue="Weather", style="Weather", s=100, ax=ax)
    ax.set_xlabel(None)
    ax.set_ylabel(PARAMETER_LABELS.get(par, par), fontsize=16)
    ax.tick_params(axis="both", which="major", labelsize=14)
    ax.set_title(site, fontsize=16, fontweight="bold")

    return fig, ax


def plot_time_series_with_threshold(
    cnf: pd.DataFrame,
    sites: Iterable[str],
    par: str,
    threshold: Optional[float] = None,
    threshold_label: Optional[str] = None,
    year: Optional[int] = None,
    site_col: str = "siteid1",
    below_is_good: bool = True,
) -> tuple[plt.Figure, plt.Axes]:
    """
    Line plot of one parameter over time across several sites (hue =
    site), with an optional horizontal threshold/limit line.

    Ported from two blocks in ChemFlow_ChemData_Analysis_ADW.py: the
    dissolved-oxygen-over-time plot for Brownstown Creek sites
    (threshold = 5 mg/L minimum, i.e. below_is_good=False) and the
    conductivity-over-time plot for ADW sites (threshold = 800 uS/cm
    maximum, i.e. below_is_good=True). Generalized to any parameter,
    site list, and threshold rather than hardcoded per-site blocks.

    Parameters
    ----------
    threshold : float, optional
        Value to draw as a dashed horizontal reference line (e.g. a
        minimum DO standard or a maximum conductivity target). Omit to
        plot without a reference line.
    threshold_label : str, optional
        Legend/annotation text for the threshold line.
    year : int, optional
        If given, filters to a single year (as the original DO/
        conductivity plots did for "current year" snapshots). Omit to
        plot the full time range.
    below_is_good : bool, default True
        Only affects color choice of the threshold line: True draws it
        as an upper limit (firebrick), False as a lower limit
        (firebrick, dashed) -- kept as a hook for future styling, the
        line itself is drawn identically either way.
    """
    sites = list(sites)
    data = cnf[cnf[site_col].isin(sites)]
    if year is not None:
        data = data[data["Year"] == year]

    fig, ax = plt.subplots()
    sns.lineplot(data=data, x="date1", y=par, hue=site_col, ax=ax)

    if threshold is not None:
        limit_df = pd.DataFrame({
            "x": data["date1"],
            "limit": threshold,
        })
        ax.plot(
            limit_df["x"].sort_values(), [threshold] * len(limit_df),
            linestyle="--", linewidth=3, color="firebrick",
            label=threshold_label or f"{threshold} limit",
        )

    ax.set_xlabel(None)
    ax.set_ylabel(PARAMETER_LABELS.get(par, par), fontsize=16)
    ax.tick_params(axis="both", which="major", labelsize=14)
    if threshold is not None:
        ax.legend(fontsize=10)

    return fig, ax
