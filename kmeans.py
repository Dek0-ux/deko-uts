from __future__ import annotations

import numpy as np
import pandas as pd

from .common import clean_json_records
from .recommendations import build_recommendations

def run_kmeans(w):
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import silhouette_score
    df = w.get("clean")
    cols = w.get("columns", {})
    tx, cust, date, total = cols.get("transaction"), cols.get("customer"), cols.get("date"), cols.get("total")
    if df is None or not cust or not tx or not total:
        raise ValueError("K-Means RFM memerlukan kolom Customer_ID, Transaction_ID, dan Line_Total (atau kolom yang dipetakan).")
    tmp = df.dropna(subset=[cust, tx]).copy()
    if tmp.empty: raise ValueError("Tidak ada pelanggan dan transaksi valid untuk RFM.")
    ref_date = (tmp[date].max().normalize() + pd.Timedelta(days=1)) if date and tmp[date].notna().any() else pd.Timestamp.today().normalize()
    tmp["_value"] = pd.to_numeric(tmp[total], errors="coerce").fillna(0)
    rfm = tmp.groupby(cust).agg(
        last_purchase=(date, "max") if date else (tx, "last"),
        Frequency=(tx, "nunique"),
        Monetary=("_value", "sum")
    ).reset_index().rename(columns={cust:"Customer_ID"})
    if date:
        rfm["Recency"] = (ref_date - pd.to_datetime(rfm["last_purchase"], errors="coerce")).dt.days
    else:
        rfm["Recency"] = np.nan
    rfm = rfm.drop(columns=["last_purchase"])
    features = ["Frequency","Monetary"] + (["Recency"] if rfm["Recency"].notna().any() else [])
    rfm = rfm.replace([np.inf,-np.inf], np.nan).dropna(subset=features)
    if len(rfm) < 3: raise ValueError("Jumlah pelanggan valid terlalu sedikit untuk segmentasi.")
    # Log transform nonnegative skewed variables; shift monetary if negative values exist.
    model_df = rfm[features].astype(float).copy()
    log_features = []
    for c in features:
        if (model_df[c] >= 0).all():
            model_df[c] = np.log1p(model_df[c])
            log_features.append(c)
    scaler = StandardScaler()
    X = scaler.fit_transform(model_df)
    max_k = min(8, len(rfm)-1)
    candidates = list(range(2, max_k+1))
    scores = []
    for k in candidates:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        sil = float(silhouette_score(X, labels)) if len(set(labels)) > 1 and len(rfm) > k else None
        scores.append({"k":k,"inertia":float(km.inertia_),"silhouette":sil})
    # Select highest silhouette; fall back to elbow-compatible k=3 if possible.
    valid_scores = [s for s in scores if s["silhouette"] is not None]
    chosen = max(valid_scores, key=lambda x:x["silhouette"])["k"] if valid_scores else min(3, max_k)
    model = KMeans(n_clusters=chosen, random_state=42, n_init=10)
    rfm["Cluster"] = model.fit_predict(X)
    profile = rfm.groupby("Cluster").agg(Customer_Count=("Customer_ID","count"),
        Recency_Mean=("Recency","mean"), Frequency_Mean=("Frequency","mean"),
        Monetary_Mean=("Monetary","mean"), Recency_Median=("Recency","median"),
        Frequency_Median=("Frequency","median"), Monetary_Median=("Monetary","median")).reset_index()
    # Compact cluster summaries used by recommendations and report metadata.
    chart_clusters = [{"cluster": int(r["Cluster"]), "count": int(r["Customer_Count"]),
        "recency": round(float(r["Recency_Mean"]), 2), "frequency": round(float(r["Frequency_Mean"]), 2),
        "monetary": round(float(r["Monetary_Mean"]), 2),
        "monetary_median": round(float(r["Monetary_Median"]), 2)}
        for _, r in profile.iterrows()]
    w["rfm"], w["cluster_profile"], w["clustered"] = rfm, profile, rfm.copy()
    w["kmeans_model"] = {
        "estimator": model,
        "scaler": scaler,
        "features": features,
        "log_features": log_features,
    }
    w["kmeans_meta"] = {"reference_date":str(ref_date.date()),"features":features,"scaling":"StandardScaler",
        "log_transform":"log1p pada fitur nonnegatif","candidate_scores":scores,"chosen_k":chosen,
        "selection_note":"k dipilih dari silhouette tertinggi di antara kandidat yang valid; tetap perlu interpretasi bisnis.",
        "clusters": chart_clusters, "total_customers": int(len(rfm))}
    w["charts"] = {}
    w["status"]["kmeans"] = "success"
    w.setdefault("predictions", {}).pop("kmeans_segment", None)
    w["recommendations"] = build_recommendations(w)
    return {"customers":len(rfm),"clusters":chosen,"profile":clean_json_records(profile,20),"meta":w["kmeans_meta"]}
