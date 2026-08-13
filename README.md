# ChemFlow (consolidated)

A single Streamlit app replacing four previously separate scripts:

- `ChemFlow_ChemData_Analysis.py`
- `ChemFlow_Statistics_Clean.py`
- `ChemFlow_Grades_Clean.py`
- `ChemFlow_ChemData_Analysis_ADW.py`

## Run it

```bash
pip install -r requirements.txt
streamlit run chemflow_app.py
```

## Project layout

```
chemflow_app.py       Streamlit UI (upload, site selection, watershed
                       mapping, run analysis, view/download results)
chemflow/
  data.py               Load + clean the CnF database CSV, split by site
  stats.py               Summary statistics (par_stats, yearly_stats,
                          5-year stats, E. coli geomeans, watershed rollup)
  trends.py               Seasonal Mann-Kendall trend testing
  grading.py               A-F letter grading for TP, TSS, E. coli
  plotting.py               Generalized plot functions (boxplots, trend
                          charts, correlation heatmaps, sediment-P scatter)
  export.py                 PNG figure export + Excel workbook export
```

## What changed vs. the original three scripts

1. **`Grades_Clean.py` is no longer standalone-broken.** The original
   relied on global variables (`CnFDict`, `monitoring_sites`, `par_stats`,
   `MH`) left in memory from a prior script run, and would raise a
   `NameError` if run on its own. `chemflow.grading.compute_grades()` now
   takes all of that as explicit function arguments.
2. **Interactive prompts moved to Streamlit widgets.** `askdirectory()`,
   `input()`, and the console watershed-mapping loop are now a file
   uploader, multiselects, and an editable table (step 3 in the app).
3. **~15 duplicated plotting blocks consolidated into ~6 reusable
   functions** in `chemflow/plotting.py`, parameterized by site/parameter
   instead of copy-pasted per site.
4. **Outputs now actually get written.** Both original scripts had
   Excel-export lines present but commented out, and every figure only
   ever appeared via `plt.show()`. This version saves figures as PNG
   (via download buttons, or `chemflow.export.save_figure()` for a
   scripted bulk export) and writes all stats/trends/grades to one
   `.xlsx` workbook per run.
5. **The lab-upload CSV step is flagged, not ported.** The original
   `ChemFlow_ChemData_Analysis.py` loaded a second file
   (`{year}_Chemistry_Laboratory_GDB_Upload.csv`) and split it into a
   `DataDict` that was never referenced again anywhere in any of the
   three scripts. It's kept as `chemflow.data.load_lab_upload_LEGACY()`
   for reference but is **not** called from the app. See the "Legacy"
   expander in the app and the module docstring in `chemflow/data.py`
   for details -- confirm with whoever maintains the ArcGIS export
   pipeline before deleting it entirely.
6. **Grading edge cases preserved, not silently fixed.** The original
   TP/TSS score bands have small gaps between cutoffs (e.g. a score of
   exactly `0.8` for TP matches none of the `if score > 0.8 / elif
   0.6 < score < 0.8` branches). `chemflow/grading.py` reproduces this
   behavior as-is and documents it in a comment rather than changing the
   grading thresholds without sign-off.

## Known open item

`monitoring_sites` in the original scripts sometimes meant "every site
with data this year" and sometimes meant "the smaller list graded in
Grades_Clean.py" (`MH` sites only). The app exposes both as separate
selections in step 2 (`monitoring_sites` for stats/trends,
`mh_sites`/grading subset) so you can decide per-run rather than have it
hardcoded.

## What `ChemFlow_ChemData_Analysis_ADW.py` added

A fourth script was reviewed after the initial consolidation. Most of it
duplicated logic already covered by the generalized plotting/stats
functions (more per-site boxplots, sediment-P regressions, YSI panels --
all reproducible with the existing `chemflow.plotting` functions on a
different site list). Five things were genuinely new and have been added:

1. **Decadal comparison stats** (`chemflow.stats.compute_decadal_comparison_stats`)
   -- a recent 5-year window vs. the 5 years before that, for both
   general parameter stats and E. coli geomeans. Optional checkbox in
   step 4 of the app; results appear in the Summary stats tab.
2. **Combined site-group stats** (`chemflow.stats.describe_group`) --
   pools several sites into one combined `.describe()`, rather than one
   column per site (used for the original's Detroit/Ecorse/investigative-
   site tables). New "Site groups" tab in the app, with an ad hoc site
   multiselect rather than the three hardcoded groups.
3. **Weather-conditioned scatter plots**
   (`chemflow.plotting.plot_weather_conditioned_scatter` /
   `classify_weather`) -- colors samples by whether rain/storm keywords
   appear in `weather1`/`weather2` text columns. New plot type in the
   Plots tab; only usable on datasets that actually have those columns.
4. **Threshold time-series plots**
   (`chemflow.plotting.plot_time_series_with_threshold`) -- a
   multi-site line plot over time with an optional horizontal
   limit/threshold line, generalized from the original's
   dissolved-oxygen and conductivity plots (each previously a hardcoded,
   one-off block). New plot type in the Plots tab.
5. **A conflicting grading scheme.** The `_ADW.py` scoring block
   used an E. coli reference of 1000 MPN/100mL (Partial Body Contact
   Standard) instead of 300 (Full Body Contact Standard, the value in
   `Grades_Clean.py`), and classified TP thresholds by an explicit
   main-stem site list (`MH`/`BC`/`ADW23`) rather than a blanket
   `'ADW' in site name` check -- meaning `ADW23` graded differently
   depending on which script you ran. **This was not resolved
   automatically.** `chemflow.grading.compute_grades()` now takes
   `ecoli_reference` and `main_stem_sites` as parameters, and the app
   has a "3b. Grading scheme" radio button so you pick which convention
   to report under (or compare both, by re-running with each selected).
   Confirm with whoever owns the grading methodology which one should
   become the standard going forward.

## Verified against a real CnF database

The pipeline (load -> stats -> 5yr/decadal windows -> Mann-Kendall
trends -> both grading schemes -> all plot types -> Excel export) was
run end-to-end against a real `2024_CnFDatabase_AllData` export (6,101
rows, 142 sites, 2003-2024) during development, not just synthetic
data. That test caught one real bug, now fixed:

- **Year-axis boxplots with long date ranges.** `plot_site_boxplot_by_year`
  and `plot_site_comparison_boxplot` originally let seaborn place every
  year as its own x-tick with no rotation. Real sites often have 15-22
  years of data, and the tick labels overlapped into an unreadable
  smear. Both functions now use `_thin_year_xticks()`, which rotates
  labels and, past 12 years, thins them to an evenly spaced subset.
- **Site-axis overlap in `plot_multi_site_boxplot`** (the "Multi-site
  comparison (side-by-side)" plot type). Labels were only rotated when
  an optional `site_labels` dict was passed in -- which the app never
  does -- so with more than ~5-6 sites the site IDs on the x-axis ran
  into each other. Labels are now always rotated regardless of
  `site_labels`. All three of these boxplot functions also call a new
  `_ensure_fig_width()` helper, which widens the figure based on the
  number of x-axis categories and calls `tight_layout()`, so labels
  have room to breathe even when Streamlit renders the figure into a
  narrower column than a standalone test would use.

## Stress-tested against edge cases

20 edge cases (empty/malformed CSVs, all-NaN columns, missing
reference sites, zero-variance data, nonexistent sites/parameters,
etc.) were run against the pipeline. Three real crashes were found and
fixed:

- **All-NaN parameter column crashed plotting.** A site/parameter combo
  with zero valid readings raised an obscure seaborn
  `UnboundLocalError` in `plot_site_boxplot_by_year()` and
  `plot_site_comparison_boxplot()`. Both now show a "No data" text
  placeholder instead of crashing.
- **Sediment-phosphorus regression crashed on zero-variance TSS.** If
  every TSS reading at a site was identical, `sm.add_constant()`
  dropped the intercept column and the downstream `x.iloc[:, 1]` lookup
  raised an `IndexError`. `plot_sediment_phosphorus()` now detects this,
  skips the regression line, and returns `r_squared=None` (the app
  checks for `None` before displaying it).
- **One bad grading reference crashed the entire analysis run.** If an
  ADW site's TP reference (ADW06) was missing from the loaded data,
  `compute_grades()` raised and aborted grading for every site, not
  just the one that failed. It now catches this per site/parameter,
  marks that cell `'N/A'`, and returns a list of warnings that the app
  displays with `st.warning()` instead of crashing.

Also hardened: the CSV upload step now catches a missing `date1`/
`siteid1` column, or a file that's empty after storm filtering, with a
clear `st.error()`/`st.warning()` instead of an unhandled traceback.

Two other exceptions were confirmed to be intentional, not bugs: a CSV
missing the `date1` column, and calling the Excel export with no data
at all, both already raised clear `ValueError`s describing the problem
-- that's the intended behavior, not something to fix.

## Title/label overlap in the multi-site comparison chart

A follow-up report of "overlapping titles" traced to two related
issues in `plot_site_comparison_boxplot()` (the "Multi-site comparison
(stacked)" plot type), both now fixed:

- **`fig.suptitle()` overlapped the top panel.** `_ensure_fig_width()`
  (which calls `fig.tight_layout()`) was being called *before*
  `fig.suptitle()` was set, so `tight_layout()` laid out the panels
  with no space reserved for a title that didn't exist yet. Fixed by
  setting the title first; `_ensure_fig_width()` also now reserves a
  5% top margin via `tight_layout(rect=...)` as a second line of
  defense against this reordering happening again.
- **Stacked y-axis labels overlapped each other.** Each panel had its
  own `ax.set_ylabel()` call, but a label like "E. coli [MPN/100mL]"
  rotated 90 degrees at fontsize 14 is taller than a single compact
  subplot row -- so the text spilled into the neighboring panel
  regardless of the gap between them. Replaced with a single
  `fig.supylabel()` shared across the whole figure. Verified clean with
  2 and 3 stacked sites.
