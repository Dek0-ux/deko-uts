"""Apriori and K-Means behavior tests for the Streamlit analysis layer."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from streamlit.testing.v1 import AppTest

import app
from test_support import analyzed_workspace
from modules.ui import _overview_analysis_metrics, _overview_business_metrics
from modules.prediction import (
    forecast_monthly_series,
    monthly_target_series,
    predict_customer_segment,
    recommend_from_basket,
)


checks = {}
workspace = analyzed_workspace()
readiness = workspace["apriori_ready"]

suggested = app.run_apriori(
    workspace,
    min_support=readiness["suggested_support"],
    min_confidence=0.3,
)
checks["suggested support yields itemsets and rules"] = (
    suggested["itemsets"] > 0 and suggested["rules"] > 0
)
checks["engine and absolute support are reported"] = (
    suggested["meta"]["engine"] in ("mlxtend", "fallback-pandas")
    and isinstance(suggested["meta"]["support_absolute"], int)
)
relaxed = app.run_apriori(workspace, min_support=0.9, min_confidence=0.3)
checks["high support relaxes and records notes"] = (
    bool(relaxed["meta"]["notes"]) and relaxed["itemsets"] > 0
)
try:
    app.run_apriori(workspace, min_support=5, min_confidence=0.3)
    checks["invalid support rejected"] = False
except ValueError:
    checks["invalid support rejected"] = True

kmeans = app.run_kmeans(workspace)
metadata = workspace["kmeans_meta"]
checks["K-Means returns clusters and profile"] = (
    kmeans["clusters"] >= 2 and bool(kmeans["profile"])
)
checks["K-Means includes evaluation metadata"] = (
    bool(metadata["clusters"])
    and bool(metadata["candidate_scores"])
    and metadata["total_customers"] > 0
)
sample_customer = workspace["rfm"].iloc[0]
predicted_cluster = predict_customer_segment(
    workspace["kmeans_model"],
    sample_customer["Recency"],
    sample_customer["Frequency"],
    sample_customer["Monetary"],
)
checks["K-Means predicts a known RFM profile consistently"] = (
    predicted_cluster == int(sample_customer["Cluster"])
)
try:
    predict_customer_segment(
        workspace["kmeans_model"],
        sample_customer["Recency"],
        sample_customer["Frequency"],
        -1,
    )
    checks["K-Means rejects negative RFM inputs"] = False
except ValueError:
    checks["K-Means rejects negative RFM inputs"] = True
app.run_apriori(
    workspace,
    min_support=readiness["suggested_support"],
    min_confidence=0.3,
)
top_rule = workspace["rules"].sort_values("lift", ascending=False).iloc[0]
basket = set(top_rule["antecedents"])
basket_recommendations = recommend_from_basket(workspace["rules"], basket, limit=5)
checks["Apriori recommends consequents from a selected basket"] = (
    not basket_recommendations.empty
    and bool(
        (set(top_rule["consequents"]) - basket).intersection(
            basket_recommendations["product"]
        )
    )
)
monthly_sales = monthly_target_series(
    workspace["clean"],
    workspace["columns"],
    "Penjualan bersih",
)
monthly_transactions = monthly_target_series(
    workspace["clean"],
    workspace["columns"],
    "Jumlah transaksi",
)
monthly_units = monthly_target_series(
    workspace["clean"],
    workspace["columns"],
    "Unit terjual",
)
checks["BI supports sales, transaction, and unit targets"] = (
    len(monthly_sales) == len(monthly_transactions) == len(monthly_units) == 12
    and monthly_transactions.sum() == workspace["clean"][
        workspace["columns"]["transaction"]
    ].nunique()
)
future_sales = forecast_monthly_series(monthly_sales, horizon=12)
checks["BI forecast creates the selected 12 future months"] = (
    len(future_sales) == 12
    and future_sales.iloc[0]["month"] == str(monthly_sales.index[-1] + 1)
    and future_sales.iloc[-1]["month"] == str(monthly_sales.index[-1] + 12)
)
moving_average = forecast_monthly_series(
    monthly_sales,
    horizon=3,
    method="Rata-rata bergerak 3 bulan",
)
checks["BI moving-average forecast uses the recent three-month level"] = (
    len(moving_average) == 3
    and all(
        abs(value - monthly_sales.iloc[-3:].mean()) < 1e-8
        for value in moving_average["forecast"]
    )
)
try:
    forecast_monthly_series(monthly_sales.iloc[:2], horizon=12)
    checks["BI forecast requires sufficient history"] = False
except ValueError:
    checks["BI forecast requires sufficient history"] = True
checks["recommendations include analysis results"] = (
    len(workspace["recommendations"]) >= 3
    and all("priority" in item for item in workspace["recommendations"])
)
dashboard_metrics = {
    label: (value, help_text)
    for label, value, help_text in _overview_analysis_metrics(workspace)
}
best_rule = workspace["rules"].sort_values("lift", ascending=False).iloc[0]
chosen_silhouette = next(
    score["silhouette"] for score in metadata["candidate_scores"]
    if score["k"] == metadata["chosen_k"]
)
checks["overview cards reflect Apriori and K-Means outputs"] = (
    dashboard_metrics["Apriori · Frequent itemsets"][0] == app.thousands(len(workspace["itemsets"]))
    and dashboard_metrics["Apriori · Association rules"][0] == app.thousands(len(workspace["rules"]))
    and dashboard_metrics["Apriori · Lift rule tertinggi"][0] == f"{best_rule['lift']:.2f}×"
    and best_rule["antecedents_text"] in dashboard_metrics["Apriori · Lift rule tertinggi"][1]
    and dashboard_metrics["K-Means · Pelanggan tersementasi"][0] == app.thousands(metadata["total_customers"])
    and dashboard_metrics["K-Means · Cluster terpilih"][0] == str(metadata["chosen_k"])
    and dashboard_metrics["K-Means · Silhouette terpilih"][0] == f"{chosen_silhouette:.3f}"
)
business_metrics = {
    label: (value, help_text)
    for label, value, help_text in _overview_business_metrics(workspace)
}
checks["overview business cards use actual dataset KPIs"] = (
    business_metrics["Pendapatan bersih"][0] == app.money(workspace["results"]["net_sales"])
    and business_metrics["Transaksi"][0] == app.thousands(workspace["results"]["transactions"])
    and business_metrics["Pelanggan unik"][0] == app.thousands(workspace["results"]["customers"])
    and business_metrics["Produk teratas"][0] == str(workspace["results"]["top_products"][0]["product"])
)
dashboard_ui = AppTest.from_file(
    str(Path(__file__).resolve().parent.parent / "streamlit_app.py")
)
dashboard_ui.session_state["authenticated"] = True
dashboard_ui.session_state["username"] = "dashboard-test"
dashboard_ui.session_state["active_page"] = "overview"
dashboard_ui.session_state["workspace"] = workspace
dashboard_ui.run(timeout=30)
checks["overview renders analysis cards and visualizations"] = (
    not dashboard_ui.exception
    and len(dashboard_ui.metric) == 12
    and len(dashboard_ui.get("plotly_chart")) >= 4
)
dashboard_ui.session_state["active_page"] = "apriori"
dashboard_ui.run(timeout=30)
next(
    widget for widget in dashboard_ui.multiselect
    if widget.label == "Produk dalam basket"
).set_value(sorted(map(str, top_rule["antecedents"])))
next(button for button in dashboard_ui.button if button.label == "Rekomendasikan produk").click()
dashboard_ui.run(timeout=30)
checks["Apriori basket prediction is available in the UI"] = (
    not dashboard_ui.exception
    and "apriori_basket" in dashboard_ui.session_state["workspace"]["predictions"]
)

dashboard_ui.session_state["active_page"] = "segmentation"
dashboard_ui.run(timeout=30)
next(
    button for button in dashboard_ui.button
    if button.label == "Prediksi cluster pelanggan"
).click()
dashboard_ui.run(timeout=30)
checks["K-Means profile prediction is available in the UI"] = (
    not dashboard_ui.exception
    and "kmeans_segment" in dashboard_ui.session_state["workspace"]["predictions"]
)

dashboard_ui.session_state["active_page"] = "bi"
dashboard_ui.run(timeout=30)
next(button for button in dashboard_ui.button if button.label == "Buat forecast").click()
dashboard_ui.run(timeout=30)
checks["BI forecast is available in the UI"] = (
    not dashboard_ui.exception
    and "bi_forecast" in dashboard_ui.session_state["workspace"]["predictions"]
    and any(
        metric.label == "Total prediksi Penjualan bersih · 12 bulan"
        for metric in dashboard_ui.metric
    )
)
checks["audit findings retain before/after counts"] = (
    bool(workspace["validation_audit"])
    and all("count_before" in item and "count_after" in item
            for item in workspace["validation_audit"])
)
source = pd.DataFrame({
    "Transaction_ID": ["T1", "T2"],
    "Customer_ID": ["C1", "C2"],
    "Product_Name": ["Tea", "Coffee"],
    "Quantity": [1.0, None],
    "Unit_Price": [10.0, 20.0],
    "Line_Total": [10.0, None],
    "Category": ["Drink", None],
})
imputed, imputation_log, _ = app.preprocess(source, impute_missing=True)
checks["optional imputation leaves source unchanged"] = (
    source["Quantity"].isna().sum() == 1
    and imputed["Quantity"].isna().sum() == 0
    and imputed["Category"].isna().sum() == 0
    and any(row["step"] == "Imputasi missing values" for row in imputation_log)
)

for name, passed in checks.items():
    print(f"[{'PASS' if passed else 'FAIL'}] {name}")
if not all(checks.values()):
    sys.exit(1)
print("ALL APRIORI/KMEANS CHECKS PASSED")
