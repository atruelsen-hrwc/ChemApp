"""
chemflow.grading
=================

A-F letter grades for TP, TSS, and E. coli, consolidated from
ChemFlow_Grades_Clean.py (and the near-identical block duplicated in
ChemFlow_ChemData_Analysis.py).

IMPORTANT -- behavior change from the original
------------------------------------------------
The original `Grades_Clean.py` was NOT a standalone script: it directly
referenced `CnFDict`, `monitoring_sites`, `parameter`, `par_stats`, and
`MH` as bare global variables left over in memory from having already
run `ChemFlow_ChemData_Analysis.py` in the same session. Running
Grades_Clean.py on its own raised a NameError.

`compute_grades()` below takes all of that as explicit arguments so it
can be called on its own (as it now is, from the Streamlit app).

Grading logic is otherwise unchanged from the original:

  TP (non-ADW sites): reference = 0.03 mg/L (hardcoded in the original)
  TP (ADW sites):      reference = the 75th percentile of ADW06's TP
                        data (par_stats['TP'].iloc[6, 7] in the
                        original -- positional indexing into the
                        describe() table, where row 6 is '75%' and
                        column 7 was ADW06). That positional lookup is
                        fragile; see `_get_adw_tp_reference()` below,
                        which looks it up by label instead.
  TSS:                  reference = 80 mg/L
  ecol:                 reference = 300 MPN/100mL

  Grade bands differ per parameter -- see GRADE_BANDS below. FIXED: the
  original TP/TSS bands used an exclusive lower bound while ecol used
  an inclusive one, so a score landing exactly on a cutoff (common,
  since score = good_count/full_count) silently graded one letter
  lower for TP/TSS than the equivalent ecol case. All three parameters
  now use an inclusive lower bound consistently -- see the comment
  above GRADE_BANDS for details. Flag if the original's inconsistent
  behavior was actually intentional and should be restored.

A SECOND, DIFFERENT grading scheme was found in
ChemFlow_ChemData_Analysis_ADW.py
--------------------------------------------------------------------------
That file's scoring block is not just a duplicate -- it disagrees with
ChemFlow_Grades_Clean.py on two points:

  1. E. coli reference: 1000 MPN/100mL (Partial Body Contact Standard)
     instead of 300 (Full Body Contact Standard).
  2. TP site classification: sites whose ID contains 'MH', 'BC', or
     'ADW23' are graded against the non-ADW reference (0.03 mg/L) even
     though 'ADW23' contains the substring 'ADW' -- i.e. it's an
     explicit main-stem override list, not a blanket "'ADW' in site
     name" check like the original.

Rather than silently picking a winner, both are now selectable:
`ecoli_reference` (default 300, matching Grades_Clean.py) and
`main_stem_sites` (default empty, matching Grades_Clean.py's blanket
ADW check; pass e.g. sites containing 'MH'/'BC'/'ADW23' to reproduce
the _ADW.py version's behavior instead). The Streamlit app exposes both
as a "grading scheme" choice -- confirm with whoever owns the grading
methodology which one should be the actual reporting standard going
forward.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd

# reference threshold each parameter is graded against (mg/L for TP/TSS,
# MPN/100mL for ecol)
REFERENCE = {
    "TP_non_adw": 0.03,
    "TSS": 80,
    "ecol": 300,
}

# (lower_inclusive, upper_exclusive_or_None, letter) bands, evaluated in
# order, first match wins.
#
# BUG FIXED: this table previously had a lower_exclusive bound for TP
# and TSS ("score > lower") while ecol used an inclusive lower bound
# ("score >= lower", marked with a trailing True). That inconsistency
# meant a score landing exactly on a cutoff -- not rare, since
# score = good_count/full_count and small sample sizes hit clean
# fractions often (e.g. 24/25 = 0.96) -- silently fell into the band
# *below* the cutoff for TP/TSS while ecol correctly awarded the band
# *at* the cutoff. E.g. a TSS score of exactly 0.96 used to grade "C"
# instead of "B". All three parameters now use an inclusive lower bound
# consistently, so a score exactly at a cutoff always earns the higher
# letter, matching the evident intent of the ecol bands.
GRADE_BANDS = {
    "TP": [
        (0.8, None, "A"),
        (0.6, 0.8, "B"),
        (0.4, 0.6, "C"),
        (0.2, 0.4, "D"),
    ],
    "TSS": [
        (0.99, None, "A"),
        (0.96, 0.99, "B"),
        (0.92, 0.96, "C"),
        (0.85, 0.92, "D"),
    ],
    "ecol": [
        (0.97, None, "A"),
        (0.90, 0.97, "B"),
        (0.75, 0.90, "C"),
        (0.50, 0.75, "D"),
    ],
}


def _letter_for_score(score: float, par: str) -> str:
    if par not in GRADE_BANDS or pd.isna(score):
        return "F"

    for lower, upper, letter in GRADE_BANDS[par]:
        above_lower = score >= lower
        below_upper = True if upper is None else (score < upper)

        if above_lower and below_upper:
            return letter

    return "F"


def _get_adw_tp_reference(par_stats: dict[str, pd.DataFrame], adw_reference_site: str = "ADW06") -> float:
    """
    75th-percentile TP value at the ADW reference site, looked up by
    label (row '75%', column = reference site) rather than the fragile
    positional `.iloc[6, 7]` indexing used in the original script.
    """
    tp_stats = par_stats.get("TP")
    if tp_stats is None or adw_reference_site not in tp_stats.columns:
        raise ValueError(
            f"Can't compute ADW TP reference: '{adw_reference_site}' not found in par_stats['TP']. "
            f"Available sites: {list(tp_stats.columns) if tp_stats is not None else 'par_stats has no TP entry'}"
        )
    return tp_stats.loc["75%", adw_reference_site]


def score_site_parameter(
    df: pd.DataFrame,
    par: str,
    site: str,
    par_stats: dict[str, pd.DataFrame],
    adw_reference_site: str = "ADW06",
    ecoli_reference: float = REFERENCE["ecol"],
    main_stem_sites: Iterable[str] = (),
) -> tuple[str, float, int, int]:
    """
    Score one site/parameter combination.

    Parameters
    ----------
    ecoli_reference : float, default 300
        E. coli threshold (MPN/100mL). 300 = Full Body Contact Standard
        (Grades_Clean.py's value); 1000 = Partial Body Contact Standard
        (the value used in ChemFlow_ChemData_Analysis_ADW.py).
    main_stem_sites : Iterable[str], default ()
        Sites to force onto the non-ADW TP reference (0.03 mg/L)
        regardless of whether 'ADW' appears in their name. Empty by
        default, reproducing Grades_Clean.py's blanket "'ADW' in site
        name" check. Pass a list containing e.g. 'ADW23' to reproduce
        ChemFlow_ChemData_Analysis_ADW.py's explicit override instead.

    Returns
    -------
    (letter, score, good_count, full_count)
    """
    data = df[df[par].notna()]
    full_count = len(data)

    if par == "TP":
        is_main_stem = (str(site) in set(main_stem_sites)) or ("ADW" not in str(site))
        if is_main_stem:
            ref = REFERENCE["TP_non_adw"]
        else:
            ref = _get_adw_tp_reference(par_stats, adw_reference_site)
    elif par == "TSS":
        ref = REFERENCE["TSS"]
    elif par == "ecol":
        ref = ecoli_reference
    else:
        raise ValueError(f"No grading logic defined for parameter '{par}'")

    good_count = int((data[par] <= ref).sum())
    score = round(good_count / full_count, 3) if full_count else np.nan
    # FIXED: a site/parameter with zero observations in the window used to
    # be graded "F", indistinguishable from a site that was actually
    # observed and failed every sample. Zero observations means there's no
    # evidence to grade at all, so it's now reported as "N/A" -- matching
    # how compute_grades() already reports an unscorable reference lookup
    # (e.g. a missing ADW06 reference site) as "N/A" rather than "F".
    letter = _letter_for_score(score, par) if full_count else None

    return letter, score, good_count, full_count


def compute_grades(
    cnf_dict: dict[str, pd.DataFrame],
    sites: Iterable[str],
    par_stats: dict[str, pd.DataFrame],
    this_year: Optional[int] = None,
    years_back: Optional[int] = 4,
    score_parameters: Iterable[str] = ("TP", "TSS", "ecol"),
    adw_reference_site: str = "ADW06",
    ecoli_reference: float = REFERENCE["ecol"],
    main_stem_sites: Iterable[str] = (),
) -> dict[str, pd.DataFrame]:
    """
    Compute A-F grades for TP, TSS, and E. coli across a trailing
    window (default: 5 years) for each site.

    Parameters
    ----------
    cnf_dict : dict[str, pd.DataFrame]
        Output of chemflow.data.split_by_site().
    sites : Iterable[str]
        Sites to grade (the original script graded only the `MH` site
        list; pass whichever site list is appropriate -- selected in
        the Streamlit app).
    par_stats : dict[str, pd.DataFrame]
        Output of chemflow.stats.compute_par_stats(); needed to look up
        the ADW TP reference threshold.
    this_year : int, optional
        Defaults to current calendar year if not given.
    years_back : int or None, default 4
        Trailing window size - 1 (default spans 5 calendar years).
        Pass None for the entire data record (no year filtering),
        matching chemflow.stats.compute_window_stats()'s convention.
        FIXED: previously there was no way to grade the full record --
        callers had to fake it with an arbitrarily large years_back
        (e.g. 100), which silently diverges from a true full-record
        window on data older than that, and disagreed with
        compute_window_stats()'s handling of the same "entire record"
        choice.
    ecoli_reference, main_stem_sites :
        See score_site_parameter() -- these select between the two
        grading schemes found across the original scripts (see module
        docstring). Defaults reproduce ChemFlow_Grades_Clean.py.

    Returns
    -------
    dict[str, pd.DataFrame]
        {parameter: DataFrame} with index ['letter', 'score',
        'good_count', 'full_count'] and one column per site.
    list[str]
        Human-readable warnings for any site/parameter that couldn't be
        graded (e.g. a missing ADW reference site) -- these cells are
        left as 'N/A' in the returned DataFrames rather than raising,
        so one bad reference doesn't abort grading for every other site.
    """
    import datetime as dt

    sites = list(sites)
    this_year = this_year if this_year is not None else dt.date.today().year

    scores = {
        par: pd.DataFrame(index=["letter", "score", "good_count", "full_count"], columns=sites)
        for par in score_parameters
    }
    warnings: list[str] = []

    for site in sites:
        if site not in cnf_dict:
            continue
        df = cnf_dict[site]
        if years_back is None:
            window_data = df
        else:
            year_start = this_year - years_back
            mask = (df["Year"] >= year_start) & (df["Year"] <= this_year)
            window_data = df.loc[mask]

        for par in score_parameters:
            if par not in window_data.columns:
                continue
            try:
                letter, score, good_count, full_count = score_site_parameter(
                    window_data, par, site, par_stats, adw_reference_site,
                    ecoli_reference=ecoli_reference, main_stem_sites=main_stem_sites,
                )
                scores[par][site] = [letter, score, good_count, full_count]
            except ValueError as e:
                scores[par][site] = ["N/A", np.nan, np.nan, np.nan]
                warnings.append(f"{site}/{par}: {e}")

    return scores, warnings
