"""
chemflow_app.py
================

Streamlit app consolidating four original Python scripts:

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

from chemflow.data import load_cnf_database, split_by_site, count_missing_site_ids
from chemflow.stats import (
    DEFAULT_PARAMETERS,
    compute_par_stats,
    ecoli_geomean_by_year,
    aggregate_by_watershed,
    describe_group,
    compute_window_stats,
    ecoli_window_geomean,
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
    available_plot_styles,
    plot_style_context,
    DEFAULT_STYLE_LABEL,
    PARAMETER_LABELS,
)
from chemflow.export import save_figure, figure_to_bytes, write_results_excel

# Single source of truth for the Seasonal Mann-Kendall year exclusion, used
# both to compute mk_results and to draw plot_mk_monthly_trend, so the two
# can't silently disagree (previously the plotting function had its own
# hardcoded `!= 2007` independent of this).
MK_EXCLUDE_YEARS = (2007,)

st.set_page_config(page_title="Chemistry Data Processing Tool", layout="wide")

st.markdown(
    "<h1 style='text-align: center;'>Chemistry Data Processing Tool</h1>",
    unsafe_allow_html=True,
)

st.write(
    "The purpose of this app is to automate the process of analyzing field "
    "collected chemistry and flow data. Follow the instructions below once "
    "the field season has concluded and chemistry and flow data have been "
    "collected. "
    )

# ---------------------------------------------------------------------------
# 1. Data load
# ---------------------------------------------------------------------------
st.header("1. Load data")

# with st.expander(
#     "Legacy: lab-upload CSV (flagged for review -- currently unused downstream)",
#     expanded=False,
# ):
#     st.markdown(
#         "The original `ChemFlow_ChemData_Analysis.py` also loaded a "
#         "`{year}_Chemistry_Laboratory_GDB_Upload.csv` file and split it by "
#         "site into a `DataDict`. That dict was never used by any "
#         "downstream stats, plots, or grades in any of the three original "
#         "scripts, so it is **not** wired into this app. "
#         "`chemflow.data.load_lab_upload_LEGACY()` still exists if this "
#         "turns out to feed a step outside these three scripts -- confirm "
#         "with the ArcGIS export maintainer before removing it entirely."
#     )

cnf_file = st.file_uploader("Upload the {year}_CnFDatabase_AllData.csv file.", type="csv")
this_year = st.number_input("Most recent year of data collection:", min_value=2000, max_value=2100, value=2025)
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

missing_site_ids = count_missing_site_ids(cnf, site_col="siteid1")
if missing_site_ids:
    st.warning(
        f"{missing_site_ids:,} row(s) have a blank 'siteid1' value and have been "
        "excluded from every site, stats, and grading below. Double-check the "
        "upload if that number looks too high."
    )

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
    "Sites monitored this season:", options=all_sites, default=all_sites,
)
mh_sites = st.multiselect(
    "Sites used for grading / MH-style trend plots (subset of the above):",
    options=monitoring_sites, default=monitoring_sites,
)
available_parameters = [p for p in DEFAULT_PARAMETERS if p in cnf.columns]
parameters = st.multiselect(
    "Parameters to include in stats/trend calculations:",
    options=available_parameters,
    default=available_parameters,
    help="Only parameters present as columns in the uploaded file are offered here.",
)

if not monitoring_sites:
    st.info("Select at least one monitoring site to continue.")
    st.stop()

if not parameters:
    st.info("Select at least one parameter to continue.")
    st.stop()

# ---------------------------------------------------------------------------
# 3. Watershed mapping (replaces the interactive while-loop in
#    Statistics_Clean.py's get_site_to_watershed_mapping())
# ---------------------------------------------------------------------------
st.header("3. Map sites to watersheds")
st.caption("Edit the 'watershed' column below, then continue. Leave blank to exclude a site from watershed-level rollups.")

watershed_df = pd.DataFrame({"site": monitoring_sites, "watershed": [""] * len(monitoring_sites)})

watershed_editor_key = f"watershed_editor_{hash(tuple(monitoring_sites))}"
watershed_df = st.data_editor(
    watershed_df, num_rows="fixed", use_container_width=True, key=watershed_editor_key
)
site_to_watershed = {
    row["site"]: row["watershed"] for _, row in watershed_df.iterrows() if row["watershed"]
}

# ---------------------------------------------------------------------------
# 4. Run analysis
# ---------------------------------------------------------------------------

st.header("4. Run analysis")

st.subheader("Data Window Options")
window_option = st.radio(
    "Select the analysis time window:",
    options=["1-Year Window", "5-Year Window", "Entire Data Record"],
    captions=[
        "Data from the most recent year of data collection are analyzed.",
        "Data from the last five years are analyzed.",
        "Entire data record is analyzed.",
    ],
    index=1
)

# Map the selected option to years_back parameter
if window_option == "1-Year Window":
    years_back = 0
    window_label = f"{this_year} (1-Year)"
elif window_option == "5-Year Window":
    years_back = 4
    window_label = f"{this_year - 4}–{this_year} (5-Year)"
else:
    years_back = None
    window_label = "Full Data Record"

st.subheader("E. Coli grading scheme")
st.caption(
    "NOTE: The two original scripts disagreed on two *linked* things: the E. coli "
    "reference value, and which sites get graded against the main-stem TP "
    "reference regardless of an 'ADW' in their name. Picking a named scheme "
    "below sets both consistently; 'Custom' lets you set just the E. coli "
    "value and leaves the main-stem TP override empty (Grades_Clean.py's "
    "blanket 'ADW' check)."
)
grading_scheme = st.radio(
    "Select the E. Coli reference value to be used for letter grades:",
    options=[
        "300 MPN/100mL",
        "1000 MPN/100mL",
        "Custom",
    ],
    captions=[
        "Note: TP reference is ADW-specific for "
        "any site with 'ADW' in its ID.",
        "Note: Sites containing 'MH', 'BC', or "
        "'ADW23' are graded against the main-stem TP reference.",
        "Set your own E. coli reference value; Note: TP classification uses "
        "a blanket 'ADW' check for site IDs.",
    ],
)
if grading_scheme.startswith("300"):
    ecoli_reference = 300.0
    main_stem_sites = []
elif grading_scheme.startswith("1000"):
    ecoli_reference = 1000.0
    main_stem_sites = [s for s in monitoring_sites if ("MH" in s) or ("BC" in s) or (s == "ADW23")]
else:
    ecoli_reference = st.number_input(
        "Custom E. coli reference value (MPN/100mL)", value=300, min_value=1,
    )
    main_stem_sites = []

run = st.button("Run stats, trends, and grading", type="primary")

current_settings = (
    tuple(monitoring_sites), tuple(mh_sites), tuple(parameters),
    tuple(sorted(site_to_watershed.items())), window_option,
    ecoli_reference, tuple(main_stem_sites),
)

if run:
    with st.spinner("Computing summary statistics..."):
        par_stats = compute_par_stats(cnf_dict, monitoring_sites, parameters)
        window_stats = compute_window_stats(
            cnf_dict, monitoring_sites, parameters, this_year=this_year, years_back=years_back
        )
        ecoli_geo = ecoli_geomean_by_year(cnf_dict, monitoring_sites)
        ecoli_window_gm = ecoli_window_geomean(
            cnf_dict, monitoring_sites, this_year=this_year, years_back=years_back
        )

    with st.spinner("Computing letter grades..."):
        grades, grading_warnings = compute_grades(
            cnf_dict, mh_sites, par_stats, this_year=this_year,
            years_back=years_back,
            ecoli_reference=ecoli_reference, main_stem_sites=main_stem_sites,
        )
        for w in grading_warnings:
            st.warning(f"Could not grade {w}.")
    watershed_results = None
    if site_to_watershed:
        with st.spinner("Aggregating by watershed..."):
            watershed_results = aggregate_by_watershed(cnf_dict, site_to_watershed, parameters)

    with st.spinner("Running Seasonal Mann-Kendall trend tests..."):
        mk_results = run_mk_for_all_sites(
            cnf_dict, monitoring_sites, parameters, exclude_years=MK_EXCLUDE_YEARS
        )

    st.session_state["results"] = {
        "par_stats": par_stats,
        "window_stats": window_stats,
        "ecoli_geo": ecoli_geo,
        "ecoli_window_gm": ecoli_window_gm,
        "window_label": window_label,
        "watershed_results": watershed_results,
        "mk_results": mk_results,
        "grades": grades,
        "settings_signature": current_settings,
    }
    st.success("Data processing complete!")

results = st.session_state.get("results")

# ---------------------------------------------------------------------------
# 5. Results: stats & grades
# ---------------------------------------------------------------------------
st.header("5. Results")

if results is not None and results.get("settings_signature") != current_settings:
    st.warning(
        "Site, parameter, watershed, window, or grading-scheme selections have "
        "changed since the results below were computed. Click 'Run stats, "
        "trends, and grading' again to refresh them."
    )

tab_stats, tab_groups, tab_trends, tab_grades, tab_plots, tab_export = st.tabs(
    ["Summary stats", "Site groups", "Trends", "Grades", "Plots", "Export"]
)

def _prompt_to_run() -> None:
    st.info("Click 'Run stats, trends, and grading' in section 4 above to see this tab.")

with tab_stats:
    if results is None:
        _prompt_to_run()
    else:
        par_for_table = st.selectbox("Parameter", options=parameters, key="stats_par")
        label = results.get("window_label", "Selected Window")

        st.subheader(f"Summary Statistics — {label}: {PARAMETER_LABELS.get(par_for_table, par_for_table)}")
        st.dataframe(pd.DataFrame(results["window_stats"].get(par_for_table, {})))

        if par_for_table == "ecol":
            st.subheader("E. coli geometric means by year")
            st.dataframe(pd.DataFrame(results["ecoli_geo"]))
            st.subheader(f"E. coli Geometric Mean ({label}) by site")
            st.dataframe(pd.Series(results["ecoli_window_gm"], name="window_geomean").to_frame())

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

with tab_groups:
    st.caption(
        "NOTE: Combined stats across a *group* of sites pooled together (not one "
        "column per site) -- from ChemFlow_ChemData_Analysis_ADW.py's "
        "Detroit_stats/Ecore_stats/Invest_stats pattern. Useful for "
        "sub-watershed or single investigative-site summaries."
    )
    group_sites = st.multiselect("Sites to pool into one group", options=all_sites, key="group_sites")
    group_parameters = st.multiselect(
        "Parameters", options=available_parameters,
        default=available_parameters, key="group_params",
    )
    if group_sites:
        st.dataframe(describe_group(cnf, group_sites, group_parameters))
    else:
        st.info("Select one or more sites to see combined stats.")

with tab_trends:
    if results is None:
        _prompt_to_run()
    else:
        par_for_trend = st.selectbox("Parameter", options=parameters, key="trend_par")
        mk_table = results["mk_results"].get(par_for_trend)
        if mk_table is not None:
            st.dataframe(mk_table)
        else:
            st.info("No trend results for this parameter.")

with tab_grades:
    if results is None:
        _prompt_to_run()
    else:
        for par, frame in results["grades"].items():
            st.subheader(PARAMETER_LABELS.get(par, par))
            if frame.shape[1] == 0:
                st.info("No sites selected for grading -- pick at least one site in "
                        "'Sites used for grading' (section 2) and re-run.")
            else:
                st.dataframe(frame)

with tab_plots:
    st.subheader("Generate a plot")
    col_type, col_style = st.columns([3, 2])
    with col_type:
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
    with col_style:
        plot_style = st.selectbox(
            "Plot style",
            available_plot_styles(),
            index=0,  # "Default (current)" is always first
            key="plot_style",
        )

    fig = None
    fig_name = "chemflow_figure"

    # Build, render and export the figure inside the style context so the
    # selected style applies to this plot only and rcParams are restored after.
    with plot_style_context(plot_style):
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
            else:
                st.info("Select at least one site to compare.")

        elif plot_type == "Multi-site comparison (side-by-side)":
            sites = st.multiselect("Sites to compare", monitoring_sites, default=monitoring_sites[:5])
            par = st.selectbox("Parameter", parameters, key="p3")
            if sites:
                fig, _ = plot_multi_site_boxplot(cnf, sites, par, site_col="siteid1")
                fig_name = f"{par}_by_site"
            else:
                st.info("Select at least one site to compare.")

        elif plot_type == "Sediment phosphorus (TSS vs TP)":
            site = st.selectbox("Site", monitoring_sites, key="sedp_site")
            fig, _, r2 = plot_sediment_phosphorus(cnf_dict, site)
            if r2 is not None:
                st.caption(f"R² = {r2:.3f}")
            fig_name = f"{site}_sediment_phosphorus"

        elif plot_type == "Monthly trend (Mann-Kendall)":
            site = st.selectbox("Site", monitoring_sites, key="mk_site")
            par = st.selectbox("Parameter", parameters, key="p4")
            mk_result = results["mk_results"].get(par, pd.DataFrame()).get(site) if results is not None else None
            if mk_result is not None:
                fig_ax = plot_mk_monthly_trend(
                    cnf_dict[site], date_col="date1", value_col=par,
                    mk_result=mk_result.to_dict(), site_label=site,
                    exclude_years=MK_EXCLUDE_YEARS,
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
                "NOTE: From ChemFlow_ChemData_Analysis_ADW.py's dissolved-oxygen and "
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
            else:
                st.info("Select at least one site to plot.")

        elif plot_type == "Weather-conditioned scatter":
            st.caption(
                "NOTE: From ChemFlow_ChemData_Analysis_ADW.py's ADW05 TMDL-justification "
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
                type="primary"
            )

with tab_export:
    if results is None:
        _prompt_to_run()
    else:
        st.subheader("Export results")
        # st.markdown(
        #     "Writes summary stats, 5-year stats, Mann-Kendall trend results, "
        #     "and letter grades to a single Excel workbook."
        # )
        st.caption(
            f"'ParStats_*' sheets are full-history stats; '{results.get('window_label', 'Window')}"
            f"_*' sheets reflect the Data Window Options selection used for the run above."
        )
        buffer = io.BytesIO()
        write_results_excel(
            buffer,
            par_stats=results["par_stats"],
            window_stats=results["window_stats"],
            window_label=results.get("window_label", "Window"),
            mk_results=results["mk_results"],
            grades=results["grades"],
        )
        st.download_button(
            f"Download {this_year}_ChemFlow_Results.xlsx",
            data=buffer.getvalue(),
            file_name=f"{this_year}_ChemFlow_Results.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary"
        )
        # st.caption(
        #     "To save every plot as PNG in bulk rather than one at a time from "
        #     "the Plots tab, use the 'Generate a plot' controls per site/"
        #     "parameter combination you need, or extend this tab with a loop "
        #     "over chemflow.plotting functions + chemflow.export.save_figure()."
        # )
