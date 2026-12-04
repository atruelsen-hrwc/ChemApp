"""
chemflow.data
=============

Loading and preparing the CnF ("Chemistry and Flow") master database.

Source of this logic
---------------------
Consolidated from the near-identical loading blocks that appeared in both
ChemFlow_ChemData_Analysis.py and ChemFlow_Statistics_Clean.py:

    CnF = pd.read_csv(data_file)
    CnF['date1'] = pd.DatetimeIndex(CnF['date1']).normalize()
    CnF['Year'] = CnF['date1'].dt.year
    CnF = CnF[CnF['Storm'] != 'yes']
    CnF = CnF[CnF['Storm'] != 'Yes']
    ...
    CnFDict = {site: CnF[CnF.siteid1 == site] for site in CnF.siteid1.unique()}

Both scripts also built `year_ref` as a duplicate of `Year` cast to
int64, but `year_ref` was never referenced anywhere afterward -- it is
dropped here as dead code. If a future workflow needs it, re-add a
column via `df['year_ref'] = df['Year']`.
"""

from __future__ import annotations

from io import BytesIO
from typing import Union

import pandas as pd


def load_cnf_database(file: Union[str, BytesIO], drop_storm_events: bool = True) -> pd.DataFrame:
    """
    Load and clean the {year}_CnFDatabase_AllData.csv master file.

    Parameters
    ----------
    file : str or file-like
        Path to the CSV, or a file-like object (e.g. from
        st.file_uploader in the Streamlit app).
    drop_storm_events : bool, default True
        If True, rows flagged 'yes'/'Yes' in the 'Storm' column are
        removed, matching the original scripts' behavior. Set to False
        if you want storm-event samples included (e.g. for a dedicated
        storm-response analysis).

    Returns
    -------
    pd.DataFrame
        The cleaned CnF data with 'date1' parsed to a normalized
        datetime and a 'Year' column added.
    """
    cnf = pd.read_csv(file)

    if "date1" not in cnf.columns:
        raise ValueError(
            "Expected a 'date1' column in the CnF database CSV but did not find one. "
            f"Columns present: {list(cnf.columns)}"
        )

    cnf["date1"] = pd.DatetimeIndex(cnf["date1"]).normalize()
    cnf = cnf.sort_values(by="date1")
    cnf["Year"] = cnf["date1"].dt.year

    if drop_storm_events and "Storm" in cnf.columns:
        cnf = cnf[~cnf["Storm"].isin(["yes", "Yes"])]

    return cnf.reset_index(drop=True)


def split_by_site(df: pd.DataFrame, site_col: str = "siteid1") -> dict[str, pd.DataFrame]:
    """
    Split a CnF-style DataFrame into a dict of {site_id: DataFrame}.

    This is the CnFDict-building step from the original scripts,
    generalized to accept any site-id column name (the original
    scripts used 'siteid1' for the CnF database and 'siteid' for the
    separate lab-upload file -- see load_lab_upload_LEGACY below).

    Rows with a missing/blank site id are dropped rather than becoming
    a phantom NaN-keyed entry. Bug fixed here: `df[site_col].unique()`
    includes NaN when any row has a blank site id, and `df[df[site_col]
    == nan]` silently produces an empty-but-present dict entry keyed by
    a float NaN. Callers that then do `sorted(cnf_dict.keys())` (as the
    Streamlit app does) would crash with
    `TypeError: '<' not supported between instances of 'float' and 'str'`
    the moment any row in the uploaded CSV has a blank siteid1 -- a
    realistic, easy-to-hit case for hand-maintained field data.
    """
    if site_col not in df.columns:
        raise ValueError(f"Column '{site_col}' not found. Columns present: {list(df.columns)}")

    valid = df[df[site_col].notna()]
    return {site: valid[valid[site_col] == site].copy() for site in valid[site_col].unique()}


def count_missing_site_ids(df: pd.DataFrame, site_col: str = "siteid1") -> int:
    """
    Number of rows with a missing/blank value in `site_col` -- i.e. rows
    that split_by_site() will silently drop. Callers (the Streamlit app)
    should surface this to the user rather than let those rows vanish
    with no indication.
    """
    if site_col not in df.columns:
        return 0
    return int(df[site_col].isna().sum())


# ---------------------------------------------------------------------------
# TODO / FLAGGED FOR REVIEW
# ---------------------------------------------------------------------------
# The original ChemFlow_ChemData_Analysis.py began by loading a second,
# separate file:
#
#     {year}_Chemistry_Laboratory_GDB_Upload.csv
#
# and splitting it by 'siteid' into a `DataDict`. That dict (and the
# `data` DataFrame it came from) was never referenced again anywhere in
# any of the three original scripts -- no stats, plots, or grades used
# it. It appears to be a leftover/dead step from an earlier workflow.
#
# It is intentionally NOT wired into the consolidated app's main flow.
# The loader below is kept, unused, in case this file turns out to feed
# a QA/QC step that happens *before* the CnF database is built (i.e.
# outside the scope of these three scripts) -- confirm with whoever
# maintains the ArcGIS export pipeline before deleting this function.
# ---------------------------------------------------------------------------
def load_lab_upload_LEGACY(file: Union[str, BytesIO]) -> pd.DataFrame:
    """
    UNUSED DOWNSTREAM -- flagged for review, see module-level TODO above.

    Loads the raw {year}_Chemistry_Laboratory_GDB_Upload.csv lab export.
    Kept only for reference; not called anywhere in chemflow_app.py.
    """
    return pd.read_csv(file)
