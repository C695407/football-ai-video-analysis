"""Per-match data quality report.

The report reads artifacts a finished run already wrote. It does not rerun
detection, tracking, calibration, metrics, or the match report, and it does
not rewrite those files. Unknown values stay null.
"""
