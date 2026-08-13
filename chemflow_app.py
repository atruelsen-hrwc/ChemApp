"""
chemflow_app.py
================

Streamlit app consolidating the four original ChemFlow scripts:

    - ChemFlow_ChemData_Analysis.py
    - ChemFlow_Statistics_Clean.py
    - ChemFlow_Grades_Clean.py
    - ChemFlow_ChemData_Analysis_ADW.py

into a single interactive workflow. All data-loading, stats, trend
testing, grading, and plotting logic lives in the chemflow/ package;
this file is UI orchestration only.

Run with:
    streamlit run chemflow_app.py
"""

from __future__ import annotations

import io

import pandas as pd
import streamlit as st

from chemflow.data import load_cnf_database, split_by_site
from chemflow.stats import (
    DEFAULT_PARAMETERS,
    compute_par_stats,
    compute_five_year_stats,
    ecoli_geomean_by_year,
    ecoli_five_year_geomean,
    aggregate_by_watershed,
    compute_decadal_comparison_stats,
    describe_group,
)
from chemflow.trends import run_mk_for_all_sites
from chemflow.grading import compute_grades
from chemflow.plotting import (
    plot_site_boxplot_by_year,
    plot_site_comparison_boxplot,
    plot_multi_site_boxplot,
    plot_sediment_phosphorus,
    plot_mk_monthly_trend,
    plot_corr_heatmap,
    plot_weather_conditioned_scatter,
    plot_time_series_with_threshold,
    PARAMETER_LABELS,
)
from chemflow.export import save_figure, figure_to_bytes, write_results_excel

st.set_page_config(page_title="ChemFlow", layout="wide")
st.title("ChemFlow: Chemistry & Flow Data Analysis")

OUTPUT_DIR = "outputs/figures"

# ---------------------------------------------------------------------------
# 1. Data load
# ---------------------------------------------------------------------------
st.header("1. Load data")

with st.expander(
    "Legacy: lab-upload CSV (flagged for review -- currently unused downstream)",
    expanded=False,
):
    st.markdown(
        "The original `ChemFlow_ChemData_Analysis.py` also loaded a "
        "`{year}_Chemistry_Laboratory_GDB_Upload.csv` file and split it by "
        "site into a `DataDict`. That dict was never used by any "
        "downstream stats, plots, or grades in any of the three original "
        "scripts, so it is **not** wired into this app. "
        "`chemflow.data.load_lab_upload_LEGACY()` still exists if this "
        "turns out to feed a step outside these three scripts -- confirm "
        "with the ArcGIS export maintainer before removing it entirely."
    )

cnf_file = st.file_uploader("Upload the {year}_CnFDatabase_AllData.csv file", type="csv")
this_year = st.number_input("Most recent year of data collection", min_value=2000, max_value=2100, value=2025)
drop_storms = st.checkbox("Exclude storm-event samples (Storm == 'yes'/'Yes')", value=True)

if not cnf_file:
    st.info("Upload the CnF database CSV to continue.")
    st.stop()

try:
    cnf = load_cnf_database(cnf_file, drop_storm_events=drop_storms)
except ValueError as e:
    st.error(f"Couldn't read this file: {e}")
    st.stop()

if "siteid1" not in cnf.columns:
    st.error("Expected a 'siteid1' column in the CnF database CSV but did not find one.")
    st.stop()

cnf_dict = split_by_site(cnf, site_col="siteid1")
all_sites = sorted(cnf_dict.keys())
if not all_sites:
    st.warning("The file loaded, but contains no rows after storm filtering. Try unchecking 'Exclude storm-event samples' above, or double-check the upload.")
    st.stop()
st.success(f"Loaded {len(cnf):,} rows across {len(all_sites)} sites.")

# ---------------------------------------------------------------------------
# 2. Site selection (replaces the console input() prompts in
#    Statistics_Clean.py)
# ---------------------------------------------------------------------------
st.header("2. Select monitoring sites")

monitoring_sites = st.multiselect(
    "Sites monitored this season", options=all_sites, default=all_sites,
)
mh_sites = st.multiselect(
    "Sites used for grading / MH-style trend plots (subset of the above)",
    options=monitoring_sites, default=monitoring_sites,
)
parameters = st.multiselect(
    "Parameters to include in stats/trend calculations",
    options=DEFAULT_PARAMETERS,
    default=[p for p in DEFAULT_PARAMETERS if p in cnf.columns],
)

if not monitoring_sites:
    st.info("Select at least one monitoring site to continue.")
    st.stop()

# ---------------------------------------------------------------------------
# 3. Watershed mapping (replaces the interactive while-loop in
#    Statistics_Clean.py's get_site_to_watershed_mapping())
# ---------------------------------------------------------------------------
st.header("3. Map sites to watersheds")
st.caption("Edit the 'watershed' column below, then continue. Leave blank to exclude a site from watershed-level rollups.")

watershed_df = pd.DataFrame({"site": monitoring_sites, "watershed": [""] * len(monitoring_sites)})
watershed_df = st.data_editor(watershed_df, num_rows="fixed", use_container_width=True, key="watershed_editor")
site_to_watershed = {
    row["site"]: row["watershed"] for _, row in watershed_df.iterrows() if row["watershed"]
}

# ---------------------------------------------------------------------------
# 3b. Grading scheme
#
# ChemFlow_ChemData_Analysis_ADW.py used a materially different grading
# scheme than ChemFlow_Grades_Clean.py (different E. coli reference,
# different TP site classification) -- see chemflow/grading.py module
# docstring. Rather than silently pick one, both are selectable here.
# ---------------------------------------------------------------------------
st.header("3b. Grading scheme")
grading_scheme = st.radio(
    "Which grading scheme to use for letter grades?",
    options=["Original (Grades_Clean.py)", "ADW variant (ChemData_Analysis_ADW.py)"],
    captions=[
        "E. coli reference = 300 MPN/100mL (Full Body Contact Standard); "
        "TP reference is ADW-specific for any site with 'ADW' in its ID.",
        "E. coli reference = 1000 MPN/100mL (Partial Body Contact Standard); "
        "sites containing 'MH', 'BC', or 'ADW23' are graded against the "
        "main-stem TP reference even though 'ADW23' contains 'ADW'.",
    ],
)
if grading_scheme.startswith("ADW"):
    ecoli_reference = 1000.0
    main_stem_sites = [s for s in monitoring_sites if ("MH" in s) or ("BC" in s) or (s == "ADW23")]
else:
    ecoli_reference = 300.0
    main_stem_sites = []

# ---------------------------------------------------------------------------
# 4. Run analysis
# ---------------------------------------------------------------------------
st.header("4. Run analysis")
include_decadal = st.checkbox(
    "Also compute a decadal comparison (recent 5-year window vs. the "
    "5 years before that) -- from ChemFlow_ChemData_Analysis_ADW.py",
    value=False,
)
run = st.button("Run stats, trends, and grading", type="primary")

if run:
    with st.spinner("Computing summary statistics..."):
        par_stats = compute_par_stats(cnf_dict, monitoring_sites, parameters)
        five_year_stats = compute_five_year_stats(cnf_dict, monitoring_sites, parameters, this_year=this_year)
        ecoli_geo = ecoli_geomean_by_year(cnf_dict, monitoring_sites)
        ecoli_5yr = ecoli_five_year_geomean(cnf_dict, monitoring_sites, this_year=this_year)

    decadal_results = None
    if include_decadal:
        with st.spinner("Computing decadal comparison stats..."):
            decadal_results = compute_decadal_comparison_stats(
                cnf_dict, monitoring_sites, parameters, this_year=this_year
            )

    watershed_results = None
    if site_to_watershed:
        with st.spinner("Aggregating by watershed..."):
            watershed_results = aggregate_by_watershed(cnf_dict, site_to_watershed, parameters)

    with st.spinner("Running Seasonal Mann-Kendall trend tests (this can take a while for many sites)..."):
        mk_results = run_mk_for_all_sites(cnf_dict, monitoring_sites, parameters)

    with st.spinner("Computing letter grades..."):
        grades, grading_warnings = compute_grades(
            cnf_dict, mh_sites, par_stats, this_year=this_year,
            ecoli_reference=ecoli_reference, main_stem_sites=main_stem_sites,
        )
        for w in grading_warnings:
            st.warning(f"Could not grade {w} -- shown as 'N/A'.")

    st.session_state["results"] = {
        "par_stats": par_stats,
        "five_year_stats": five_year_stats,
        "ecoli_geo": ecoli_geo,
        "ecoli_5yr": ecoli_5yr,
        "decadal_results": decadal_results,
        "watershed_results": watershed_results,
        "mk_results": mk_results,
        "grades": grades,
    }
    st.success("Done.")

if "results" not in st.session_state:
    st.stop()

results = st.session_state["results"]

# ---------------------------------------------------------------------------
# 5. Results: stats & grades
# ---------------------------------------------------------------------------
st.header("5. Results")

tab_stats, tab_groups, tab_trends, tab_grades, tab_plots, tab_export = st.tabs(
    ["Summary stats", "Site groups", "Trends", "Grades", "Plots", "Export"]
)

with tab_stats:
    par_for_table = st.selectbox("Parameter", options=parameters, key="stats_par")
    st.subheader(f"5-year summary: {PARAMETER_LABELS.get(par_for_table, par_for_table)}")
    st.dataframe(pd.DataFrame(results["five_year_stats"].get(par_for_table, {})))

    if par_for_table == "ecol":
        st.subheader("E. coli geometric means by year")
        st.dataframe(pd.DataFrame(results["ecoli_geo"]))
        st.subheader("5-year E. coli geometric mean by site")
        st.dataframe(pd.Series(results["ecoli_5yr"], name="5yr_geomean").to_frame())

    if results["watershed_results"] is not None:
        _, yearly_watershed_stats, yearly_shed_ecol_geomean = results["watershed_results"]
        st.subheader("Watershed-level stats")
        if par_for_table in yearly_watershed_stats and yearly_watershed_stats[par_for_table]:
            for shed, frame in yearly_watershed_stats[par_for_table].items():
                st.markdown(f"**{shed}**")
                st.dataframe(frame)
        if not yearly_shed_ecol_geomean.empty:
            st.markdown("**Watershed E. coli geomeans**")
            st.dataframe(yearly_shed_ecol_geomean)

    if results["decadal_results"] is not None:
        st.subheader("Decadal comparison: recent 5 years vs. the prior 5 years")
        st.caption("From ChemFlow_ChemData_Analysis_ADW.py's fivten_stats/ecoli_5_10.")
        dr = results["decadal_results"]
        col_recent, col_prior = st.columns(2)
        with col_recent:
            st.markdown("**Recent window**")
            st.dataframe(pd.DataFrame(dr["recent"].get(par_for_table, {})))
        with col_prior:
            st.markdown("**Prior window**")
            st.dataframe(pd.DataFrame(dr["prior"].get(par_for_table, {})))
        if par_for_table == "ecol":
            st.markdown("**E. coli geomean, recent vs. prior window**")
            st.dataframe(pd.DataFrame({
                "recent_5yr_geomean": pd.Series(dr["ecoli_recent"]),
                "prior_5yr_geomean": pd.Series(dr["ecoli_prior"]),
            }))

with tab_groups:
    st.caption(
        "Combined stats across a *group* of sites pooled together (not one "
        "column per site) -- from ChemFlow_ChemData_Analysis_ADW.py's "
        "Detroit_stats/Ecore_stats/Invest_stats pattern. Useful for "
        "sub-watershed or single investigative-site summaries."
    )
    group_sites = st.multiselect("Sites to pool into one group", options=all_sites, key="group_sites")
    group_parameters = st.multiselect(
        "Parameters", options=DEFAULT_PARAMETERS,
        default=[p for p in DEFAULT_PARAMETERS if p in cnf.columns], key="group_params",
    )
    if group_sites:
        st.dataframe(describe_group(cnf, group_sites, group_parameters))
    else:
        st.info("Select one or more sites to see combined stats.")

with tab_trends:
    par_for_trend = st.selectbox("Parameter", options=parameters, key="trend_par")
    mk_table = results["mk_results"].get(par_for_trend)
    if mk_table is not None:
        st.dataframe(mk_table)
    else:
        st.info("No trend results for this parameter.")

with tab_grades:
    for par, frame in results["grades"].items():
        st.subheader(PARAMETER_LABELS.get(par, par))
        st.dataframe(frame)

with tab_plots:
    st.subheader("Generate a plot")
    plot_type = st.selectbox(
        "Plot type",
        [
            "Single-site boxplot by year",
            "Multi-site comparison (stacked)",
            "Multi-site comparison (side-by-side)",
            "Sediment phosphorus (TSS vs TP)",
            "Monthly trend (Mann-Kendall)",
            "Correlation heatmap",
            "Time series with threshold line",
            "Weather-conditioned scatter",
        ],
    )

    fig = None
    fig_name = "chemflow_figure"

    if plot_type == "Single-site boxplot by year":
        site = st.selectbox("Site", monitoring_sites)
        par = st.selectbox("Parameter", parameters, key="p1")
        fig, _ = plot_site_boxplot_by_year(cnf_dict, site, par)
        fig_name = f"{site}_{par}_by_year"

    elif plot_type == "Multi-site comparison (stacked)":
        sites = st.multiselect("Sites to compare", monitoring_sites, default=monitoring_sites[:2])
        par = st.selectbox("Parameter", parameters, key="p2")
        if sites:
            fig, _ = plot_site_comparison_boxplot(cnf_dict, sites, par)
            fig_name = f"{'_'.join(sites)}_{par}_comparison"

    elif plot_type == "Multi-site comparison (side-by-side)":
        sites = st.multiselect("Sites to compare", monitoring_sites, default=monitoring_sites[:5])
        par = st.selectbox("Parameter", parameters, key="p3")
        if sites:
            fig, _ = plot_multi_site_boxplot(cnf, sites, par, site_col="siteid1")
            fig_name = f"{par}_by_site"

    elif plot_type == "Sediment phosphorus (TSS vs TP)":
        site = st.selectbox("Site", monitoring_sites, key="sedp_site")
        fig, _, r2 = plot_sediment_phosphorus(cnf_dict, site)
        if r2 is not None:
            st.caption(f"R² = {r2:.3f}")
        fig_name = f"{site}_sediment_phosphorus"

    elif plot_type == "Monthly trend (Mann-Kendall)":
        site = st.selectbox("Site", monitoring_sites, key="mk_site")
        par = st.selectbox("Parameter", parameters, key="p4")
        mk_result = results["mk_results"].get(par, pd.DataFrame()).get(site)
        if mk_result is not None:
            fig_ax = plot_mk_monthly_trend(
                cnf_dict[site], date_col="date1", value_col=par,
                mk_result=mk_result.to_dict(), site_label=site,
            )
            if fig_ax:
                fig, _ = fig_ax
                fig_name = f"{site}_{par}_monthly_trend"
            else:
                st.info("Not enough monthly data to plot this site/parameter.")
        else:
            st.info("Run the analysis (step 4) first.")

    elif plot_type == "Correlation heatmap":
        site = st.selectbox("Site (or 'All sites')", ["All sites"] + monitoring_sites, key="corr_site")
        data_for_corr = cnf if site == "All sites" else cnf_dict[site]
        min_n = st.slider("Minimum paired observations to show a correlation", 5, 100, 30)
        _, _, fig, _ = plot_corr_heatmap(data_for_corr, cols=parameters, min_n=min_n)
        fig_name = f"{site}_correlation_heatmap"

    elif plot_type == "Time series with threshold line":
        st.caption(
            "From ChemFlow_ChemData_Analysis_ADW.py's dissolved-oxygen and "
            "conductivity plots -- generalized to any parameter/threshold."
        )
        sites = st.multiselect("Sites", monitoring_sites, default=monitoring_sites[:3], key="ts_sites")
        par = st.selectbox("Parameter", parameters, key="p5")
        year_filter = st.selectbox(
            "Restrict to one year?", ["All years"] + sorted(cnf["Year"].dropna().unique().tolist(), reverse=True),
            key="ts_year",
        )
        use_threshold = st.checkbox("Add a threshold/limit line", value=False, key="ts_use_threshold")
        threshold_val = None
        threshold_label = None
        if use_threshold:
            threshold_val = st.number_input("Threshold value", value=0.0, key="ts_threshold")
            threshold_label = st.text_input("Threshold label", value="Limit", key="ts_threshold_label")
        if sites:
            fig, _ = plot_time_series_with_threshold(
                cnf, sites, par,
                threshold=threshold_val if use_threshold else None,
                threshold_label=threshold_label,
                year=None if year_filter == "All years" else year_filter,
                site_col="siteid1",
            )
            fig_name = f"{par}_time_series"

    elif plot_type == "Weather-conditioned scatter":
        st.caption(
            "From ChemFlow_ChemData_Analysis_ADW.py's ADW05 TMDL-justification "
            "plot. Requires the site's data to include weather columns "
            "('weather1' = last 24h, 'weather2' = current conditions)."
        )
        site = st.selectbox("Site", monitoring_sites, key="weather_site")
        par = st.selectbox("Parameter", parameters, key="p6")
        if {"weather1", "weather2"}.issubset(cnf_dict[site].columns):
            fig, _ = plot_weather_conditioned_scatter(cnf_dict, site, par)
            fig_name = f"{site}_{par}_weather_scatter"
        else:
            st.info(f"Site '{site}' doesn't have 'weather1'/'weather2' columns in this dataset.")

    if fig is not None:
        st.pyplot(fig)
        st.download_button(
            "Download this figure (PNG)",
            data=figure_to_bytes(fig),
            file_name=f"{fig_name}.png",
            mime="image/png",
        )

with tab_export:
    st.subheader("Export all results")
    st.markdown(
        "Writes summary stats, 5-year stats, Mann-Kendall trend results, "
        "and letter grades to a single Excel workbook."
    )
    buffer = io.BytesIO()
    write_results_excel(
        buffer,
        par_stats=results["par_stats"],
        five_year_stats=results["five_year_stats"],
        mk_results=results["mk_results"],
        grades=results["grades"],
    )
    st.download_button(
        f"Download {this_year}_ChemFlow_Results.xlsx",
        data=buffer.getvalue(),
        file_name=f"{this_year}_ChemFlow_Results.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    st.caption(
        "To save every plot as PNG in bulk rather than one at a time from "
        "the Plots tab, use the 'Generate a plot' controls per site/"
        "parameter combination you need, or extend this tab with a loop "
        "over chemflow.plotting functions + chemflow.export.save_figure()."
    )
