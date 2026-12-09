"""Compatibility exports for analysis helpers; the Streamlit entry point is streamlit_app.py."""
from modules.apriori import _apriori_fallback, _rules_fallback, run_apriori
from modules.common import (
    ALLOWED_EXTENSIONS, BASE_DIR, NAV, allowed, clean_json_records, create_workspace,
    find_col, json_safe, money, read_uploaded, resolve_columns, thousands,
)
from modules.dashboard import calculate_analysis
from modules.export import build_excel_report, build_pdf_report
from modules.kmeans import run_kmeans
from modules.preprocessing import preprocess
from modules.profiling import boxplot_records, profile_data
from modules.recommendations import build_recommendations
from modules.validation import build_apriori_readiness, build_validation_audit

__all__ = [
    "_apriori_fallback",
    "_rules_fallback",
    "ALLOWED_EXTENSIONS",
    "BASE_DIR",
    "NAV",
    "allowed",
    "build_apriori_readiness",
    "build_excel_report",
    "build_pdf_report",
    "build_recommendations",
    "build_validation_audit",
    "boxplot_records",
    "calculate_analysis",
    "clean_json_records",
    "create_workspace",
    "find_col",
    "json_safe",
    "main",
    "money",
    "preprocess",
    "profile_data",
    "read_uploaded",
    "resolve_columns",
    "run_apriori",
    "run_kmeans",
    "thousands",
]


def main():
    from streamlit_app import main

    main()


if __name__ == "__main__":
    main()
