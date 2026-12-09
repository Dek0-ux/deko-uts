from __future__ import annotations

import math
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
ALLOWED_EXTENSIONS = {".xlsx", ".xls", ".csv"}

NAV = [
    ("overview", "Overview", "layout-dashboard", "Executive overview and process status"),
    ("dataset", "Dataset Management", "database", "Upload, inspect, and validate source data"),
    ("eda", "Data Profiling & EDA", "chart-no-axes-combined", "Profiling, distributions, and data quality"),
    ("preprocessing", "Data Preprocessing", "sliders-horizontal", "Cleaning rules and transformation log"),
    ("validation", "Data Validation & Audit", "shield-check", "Business-rule checks and audit trail"),
    ("apriori", "Market Basket Analysis", "network", "Frequent itemsets and association rules"),
    ("segmentation", "Customer Segmentation", "chart-scatter", "RFM features and K-Means clusters"),
    ("bi", "Business Intelligence", "chart-no-axes-combined", "Interactive retail performance dashboard"),
    ("recommendations", "Business Recommendations", "lightbulb", "Evidence-based recommendations"),
    ("reports", "Reports & Export", "file-chart-column", "Download Excel and PDF reports"),
    ("system", "System Information", "settings", "Methodology, limitations, and system status"),
    ("pengembang", "Pengembang", "user-round", "Profil pengembang aplikasi"),
]

NAV_GROUPS = (
    ("WORKSPACE", ("overview", "dataset")),
    ("ANALYSIS", ("eda", "preprocessing", "validation", "apriori", "segmentation")),
    ("INTELLIGENCE", ("bi", "recommendations")),
    ("DELIVERY", ("reports",)),
    ("SYSTEM", ("system", "pengembang")),
)

def json_safe(value):
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating,)): return None if not np.isfinite(value) else float(value)
    if isinstance(value, (pd.Timestamp, datetime)): return value.isoformat()
    if pd.isna(value): return None
    return value

def clean_json_records(df, limit=200):
    if df is None or df.empty: return []
    out = df.head(limit).copy()
    out = out.replace({np.nan: None})
    def _safe(v):
        if isinstance(v, (frozenset, set)):
            return " + ".join(sorted(map(str, v)))
        if isinstance(v, (list, tuple)):
            return [_safe(x) for x in v]
        return json_safe(v)
    return [{str(k): _safe(v) for k, v in row.items()} for row in out.to_dict("records")]

def create_workspace():
    return {"source_name": None, "raw": None, "sheets": [],
        "active_sheet": None, "clean": None, "profiling": None, "quality": None,
        "log": [], "basket": None, "itemsets": None, "rules": None, "rfm": None,
        "cluster_profile": None, "clustered": None, "kmeans_meta": None,
        "kmeans_model": None, "predictions": {},
        "results": None, "status": {}, "recommendations": [], "created_at": None,
        "apriori_ready": None, "apriori_meta": None, "validation_audit": None,
        "charts": {}, "columns": {}, "numeric_summary": [], "analysis_options": {},
        "file_size": 0, "cache_key": None}

def allowed(filename):
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS

def read_uploaded(file_obj, filename, sheet_name=None):
    filename = Path(filename.replace("\\", "/")).name or "dataset.xlsx"
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(file_obj)
        return df, [], None
    xl = pd.ExcelFile(file_obj)
    sheets = xl.sheet_names
    preferred = sheet_name if sheet_name in sheets else (
        "Data_Raw" if "Data_Raw" in sheets else sheets[0]
    )
    df = pd.read_excel(xl, sheet_name=preferred)
    return df, sheets, preferred

def find_col(df, candidates):
    norm = {re.sub(r"[^a-z0-9]", "", str(c).lower()): c for c in df.columns}
    for candidate in candidates:
        key = re.sub(r"[^a-z0-9]", "", candidate.lower())
        if key in norm: return norm[key]
    return None

def resolve_columns(df):
    return {
        "transaction": find_col(df, ["Transaction_ID", "InvoiceNo", "TransactionID", "Order_ID"]),
        "date": find_col(df, ["Transaction_Date", "InvoiceDate", "Order_Date", "Date"]),
        "customer": find_col(df, ["Customer_ID", "CustomerID", "Customer_Id"]),
        "product_id": find_col(df, ["Product_ID", "StockCode", "ProductID", "SKU"]),
        "product": find_col(df, ["Product_Name", "Description", "Product", "Item_Name"]),
        "category": find_col(df, ["Category", "Product_Category"]),
        "quantity": find_col(df, ["Quantity", "Qty"]),
        "price": find_col(df, ["Unit_Price", "UnitPrice", "Price"]),
        "discount": find_col(df, ["Discount_Rate", "Discount", "DiscountRate"]),
        "total": find_col(df, ["Line_Total", "Total", "Sales", "LineTotal", "Revenue"]),
        "region": find_col(df, ["Region", "Country", "City"]),
        "payment": find_col(df, ["Payment_Method", "PaymentMethod", "Payment"]),
    }

def money(v):
    try: return "Rp " + f"{float(v):,.0f}".replace(",", ".")
    except Exception: return "—"

def thousands(v, suffix=""):
    """Format big numbers with Indonesian thousand separator (titik), e.g. 18.513."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "—" if v is None else f"{v}{suffix}"
    if f is None or (isinstance(f, float) and not math.isfinite(f)):
        return "—"
    if f == int(f):
        return f"{int(f):,}".replace(",", ".") + suffix
    return f"{f:,.2f}".replace(",", ".") + suffix
