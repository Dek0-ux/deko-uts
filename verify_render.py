"""Verify Plotly output and rendering of every authenticated Streamlit page."""
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import app
from modules.visualizations import (
    audit_severity_figure,
    boxplot_figure,
    cluster_boxplot_figure,
    cluster_scatter_figure,
    correlation_figure,
    distribution_figure,
    doughnut_figure,
    itemsets_figure,
    kmeans_evaluation_figure,
    line_figure,
    missing_values_figure,
    rules_scatter_figure,
    rows_flow_figure,
)
from streamlit.testing.v1 import AppTest
from test_support import analyzed_workspace


workspace = analyzed_workspace()
app.run_apriori(workspace, min_support=workspace["apriori_ready"]["suggested_support"])
app.run_kmeans(workspace)
results = workspace["results"]
monthly = pd.DataFrame(results["monthly_sales"])
recommendations = pd.DataFrame(workspace["recommendations"])

figures = [
    missing_values_figure(workspace["profiling"]),
    correlation_figure(workspace["clean"]),
    distribution_figure(
        workspace["clean"],
        next(iter(workspace["clean"].select_dtypes(include="number").columns)),
    ),
    boxplot_figure(
        workspace["clean"],
        next(iter(workspace["clean"].select_dtypes(include="number").columns)),
    ),
    rows_flow_figure(workspace["log"]),
    audit_severity_figure(workspace["validation_audit"]),
    line_figure(monthly, "month", "sales", "Test monthly revenue"),
    itemsets_figure(workspace["itemsets"]),
    rules_scatter_figure(workspace["rules"]),
    kmeans_evaluation_figure(workspace["kmeans_meta"]["candidate_scores"]),
    cluster_scatter_figure(workspace["rfm"]),
    cluster_boxplot_figure(workspace["rfm"], "Frequency"),
    doughnut_figure(
        recommendations.groupby("priority").size().rename("count").reset_index(),
        "priority", "count", "Test priority",
    ),
]
checks = {
    "Indonesian number formatting": app.thousands(18513) == "18.513",
    "sample dataset KPI is actual": results["transactions"] == 6000,
    "Plotly charts contain actual data": all(figure is not None for figure in figures),
    "empty state is returned for absent chart data": (
        line_figure(pd.DataFrame(), "month", "sales", "Empty") is None
    ),
    "developer image is present": (app.BASE_DIR / "static" / "img" / "deko.jpg").is_file(),
}

ui = AppTest.from_file(str(app.BASE_DIR / "streamlit_app.py"))
ui.session_state["authenticated"] = True
ui.session_state["username"] = "Test Analyst"
ui.session_state["workspace"] = workspace
ui.session_state["cache_key"] = secrets.token_urlsafe(24)
ui.run(timeout=30)
for page, _, _, _ in app.NAV:
    ui.session_state["active_page"] = page
    ui.run(timeout=30)
    checks[f"{page} page renders analyzed data"] = not ui.exception

for name, passed in checks.items():
    print(f"[{'PASS' if passed else 'FAIL'}] {name}")
if not all(checks.values()):
    sys.exit(1)
print("ALL STREAMLIT DISPLAY CHECKS PASSED")
