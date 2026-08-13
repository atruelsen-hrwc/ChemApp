"""
chemflow
========

Consolidated data-loading, statistics, trend-testing, grading, plotting,
and export logic for the ChemFlow monitoring program.

This package replaces three previously separate, heavily-duplicated
scripts:

    - ChemFlow_ChemData_Analysis.py
    - ChemFlow_Statistics_Clean.py
    - ChemFlow_Grades_Clean.py

The Streamlit app (`chemflow_app.py`, at the project root) is the only
place user interaction (file upload, site selection, watershed mapping)
happens. Everything in this package is pure/reusable logic with no
input()/askdirectory()/plt.show() calls, so it can be tested and reused
outside of Streamlit too.
"""
