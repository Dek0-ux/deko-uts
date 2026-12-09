from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from .common import clean_json_records
from .cache import cached_preprocess, cached_profile
from .preprocessing import preprocess
from .profiling import profile_data
from .recommendations import build_recommendations
from .validation import build_apriori_readiness, build_validation_audit

def calculate_analysis(w, options=None, progress_callback=None):
    raw = w["raw"]
    options = options or {}
    w.update({
        "itemsets": None,
        "rules": None,
        "apriori_meta": None,
        "rfm": None,
        "clustered": None,
        "cluster_profile": None,
        "kmeans_meta": None,
        "kmeans_model": None,
        "predictions": {},
    })
    if w.get("cache_key"):
        clean, log, cols = cached_preprocess(
            w["cache_key"],
            raw,
            options.get("impute_missing", False),
            options.get("numeric_strategy", "median"),
            options.get("categorical_strategy", "mode"),
        )
    else:
        clean, log, cols = preprocess(raw, **options)
    w["clean"], w["log"], w["columns"] = clean, log, cols
    w["analysis_options"] = dict(options)
    if progress_callback:
        progress_callback(0.2, "Preprocessing selesai")
    if w.get("cache_key"):
        w["profiling"] = cached_profile(w["cache_key"], raw)
        w["quality"] = cached_profile(w["cache_key"], clean)
    else:
        w["profiling"] = profile_data(raw)
        w["quality"] = profile_data(clean)
    if progress_callback:
        progress_callback(0.4, "Profiling selesai")
    w["validation_audit"] = build_validation_audit(raw, clean, cols)
    w["apriori_ready"] = build_apriori_readiness(clean, cols)
    if progress_callback:
        progress_callback(0.6, "Validasi selesai")
    status = {"eda":"success", "preprocessing":"success", "validation":"success",
              "apriori":"not_run", "kmeans":"not_run", "bi":"success", "recommendations":"pending"}
    # Net sales: use line total when available; only valid positive transaction lines.
    total_col, qty_col, price_col = cols["total"], cols["quantity"], cols["price"]
    if total_col:
        sales_series = pd.to_numeric(clean[total_col], errors="coerce")
        if qty_col: sales_series = sales_series.where(pd.to_numeric(clean[qty_col], errors="coerce") > 0)
        if price_col: sales_series = sales_series.where(pd.to_numeric(clean[price_col], errors="coerce") > 0)
        net_sales = float(sales_series.sum(min_count=1) or 0)
    elif qty_col and price_col:
        net_sales = float((clean[qty_col] * clean[price_col]).sum())
    else:
        net_sales = None
    tx_col, cust_col, prod_col = cols["transaction"], cols["customer"], cols["product"]
    transactions = int(clean[tx_col].nunique()) if tx_col else None
    customers = int(clean[cust_col].nunique()) if cust_col else None
    if cust_col: customers = int(clean[cust_col].nunique(dropna=True))
    basket_size = None
    if tx_col and prod_col:
        basket_size = float(clean.groupby(tx_col)[prod_col].nunique().mean()) if len(clean) else 0.0
    qty_sold = float(clean[qty_col].sum()) if qty_col else None

    monthly = []
    if cols["date"] and total_col:
        temp = clean.dropna(subset=[cols["date"]]).copy()
        temp["_month"] = temp[cols["date"]].dt.to_period("M").astype(str)
        temp["_sales"] = pd.to_numeric(temp[total_col], errors="coerce")
        monthly = clean_json_records(temp.groupby("_month", as_index=False)["_sales"].sum().rename(columns={"_month":"month","_sales":"sales"}), 100)
    top_products = []
    if prod_col and total_col:
        top_products = clean_json_records(clean.groupby(prod_col, dropna=True)[total_col].sum().sort_values(ascending=False).head(10).rename("sales").reset_index().rename(columns={prod_col:"product"}), 10)
    categories = []
    if cols["category"] and total_col:
        categories = clean_json_records(clean.groupby(cols["category"], dropna=True)[total_col].sum().sort_values(ascending=False).head(12).rename("sales").reset_index().rename(columns={cols["category"]:"category"}), 20)
    regions = []
    if cols["region"] and total_col:
        regions = clean_json_records(
            clean.groupby(cols["region"], dropna=True)[total_col]
            .sum().sort_values(ascending=False).head(20).rename("sales")
            .reset_index().rename(columns={cols["region"]: "region"}),
            20,
        )

    w["results"] = {"source_name":w["source_name"], "raw_rows":len(raw), "clean_rows":len(clean),
        "raw_columns":len(raw.columns), "clean_columns":len(clean.columns), "net_sales":net_sales,
        "transactions":transactions, "customers":customers, "basket_size":basket_size,
        "quantity_sold":qty_sold, "monthly_sales":monthly, "top_products":top_products,
        "category_sales":categories, "region_sales":regions, "columns":cols,
        "profile":w["profiling"], "quality":w["quality"],
        "log":log, "generated_at":datetime.now().isoformat(timespec="seconds"),
        "apriori_ready":w["apriori_ready"], "validation_audit":w["validation_audit"]}
    numeric_summary = []
    num_df = clean.select_dtypes(include=np.number)
    for c in num_df.columns:
        s = num_df[c].dropna()
        if s.empty: continue
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        numeric_summary.append({"column": str(c), "count": int(s.size), "mean": float(s.mean()),
            "median": float(s.median()), "std": float(s.std()), "min": float(s.min()), "q1": q1,
            "q3": q3, "max": float(s.max()), "iqr": iqr, "outliers": outliers,
            "skewness": float(s.skew())})
    w["numeric_summary"] = numeric_summary
    w["charts"] = {}
    w["status"] = status
    if progress_callback:
        progress_callback(0.85, "KPI dan statistik selesai")
    w["recommendations"] = build_recommendations(w)
    if progress_callback:
        progress_callback(1.0, "Analisis selesai")
    return w["results"]
