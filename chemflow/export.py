"""
chemflow.export
================

Output writers. Both original scripts had these steps written but
commented out (`# writer=pd.ExcelWriter(...)`, no fig.savefig() calls
at all) -- everything here is new, not ported from commented-out code,
built to satisfy the "figures as PNG + stats/grades as Excel" output
requirement.
"""

from __future__ import annotations

import io
import os
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd


def save_figure(fig: plt.Figure, name: str, output_dir: str, dpi: int = 200) -> str:
    """
    Save a figure to {output_dir}/{name}.png (creating output_dir if
    needed) and return the path written.
    """
    os.makedirs(output_dir, exist_ok=True)
    safe_name = "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
    path = os.path.join(output_dir, f"{safe_name}.png")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def figure_to_bytes(fig: plt.Figure, dpi: int = 200) -> bytes:
    """PNG bytes for a figure, for use with st.download_button()."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


def _flatten_dict_of_frames(d: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Excel sheet names must be <=31 chars and unique; truncate safely."""
    out = {}
    seen = set()
    for key, frame in d.items():
        sheet_name = str(key)[:31]
        base = sheet_name
        i = 1
        while sheet_name in seen:
            suffix = f"_{i}"
            sheet_name = base[: 31 - len(suffix)] + suffix
            i += 1
        seen.add(sheet_name)
        out[sheet_name] = frame
    return out


def write_results_excel(
    path_or_buffer,
    par_stats: Optional[dict[str, pd.DataFrame]] = None,
    five_year_stats: Optional[dict[str, dict[str, pd.Series]]] = None,
    mk_results: Optional[dict[str, pd.DataFrame]] = None,
    grades: Optional[dict[str, pd.DataFrame]] = None,
    extra_sheets: Optional[dict[str, pd.DataFrame]] = None,
) -> None:
    """
    Write all available results tables to a single .xlsx workbook, one
    sheet per parameter/result-type.

    Parameters
    ----------
    path_or_buffer : str or file-like
        Destination path, or a BytesIO buffer (for
        st.download_button() in the Streamlit app).
    par_stats, mk_results, grades : dict[str, pd.DataFrame], optional
        Each is written as one sheet per parameter, prefixed so sheets
        from different result types don't collide
        (e.g. "ParStats_TP", "MK_TP", "Grade_TP").
    five_year_stats : dict[str, dict[str, pd.Series]], optional
        Nested {parameter: {site: Series}} -- flattened to one sheet
        per parameter with sites as columns before writing.
    extra_sheets : dict[str, pd.DataFrame], optional
        Any additional tables to include as-is (sheet name -> DataFrame).
    """
    sheets: dict[str, pd.DataFrame] = {}

    if par_stats:
        for par, frame in par_stats.items():
            sheets[f"ParStats_{par}"] = frame

    if five_year_stats:
        for par, site_dict in five_year_stats.items():
            if site_dict:
                sheets[f"5yr_{par}"] = pd.DataFrame(site_dict)

    if mk_results:
        for par, frame in mk_results.items():
            sheets[f"MK_{par}"] = frame

    if grades:
        for par, frame in grades.items():
            sheets[f"Grade_{par}"] = frame

    if extra_sheets:
        sheets.update(extra_sheets)

    if not sheets:
        raise ValueError("No results provided to write -- pass at least one of "
                          "par_stats, five_year_stats, mk_results, grades, or extra_sheets.")

    sheets = _flatten_dict_of_frames(sheets)

    with pd.ExcelWriter(path_or_buffer, engine="xlsxwriter") as writer:
        for sheet_name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=sheet_name)
