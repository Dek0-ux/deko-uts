from __future__ import annotations

import numpy as np
import pandas as pd

from .common import clean_json_records, json_safe

def profile_data(df):
    cols = []
    for c in df.columns:
        s = df[c]
        cols.append({"column": str(c), "dtype": str(s.dtype), "non_null": int(s.notna().sum()),
                     "missing": int(s.isna().sum()), "missing_pct": round(float(s.isna().mean()*100), 2),
                     "unique": int(s.nunique(dropna=True))})
    num = df.select_dtypes(include=np.number)
    stats = []
    if not num.empty:
        desc = num.describe().T.reset_index(names="column")
        stats = clean_json_records(desc, 100)
    return {"rows": int(len(df)), "columns": int(len(df.columns)), "column_profile": cols,
            "numeric_stats": stats, "duplicate_exact": int(df.duplicated().sum())}

def boxplot_records(df, features=None, group_by=None, max_outliers=150):
    """Return five-number summaries and representative outlier points for interactive boxplots."""
    if df is None or df.empty:
        return []
    numeric = df.select_dtypes(include=np.number)
    columns = [column for column in (features or numeric.columns) if column in numeric.columns]
    rows = []
    groups = [(None, df)]
    if group_by and group_by in df.columns:
        groups = list(df.groupby(group_by, sort=True, dropna=True))
    for column in columns:
        for group, frame in groups:
            values = pd.to_numeric(frame[column], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if values.empty:
                continue
            q1, median, q3 = (float(values.quantile(q)) for q in (0.25, 0.5, 0.75))
            iqr = q3 - q1
            lower_fence, upper_fence = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            inliers = values[(values >= lower_fence) & (values <= upper_fence)]
            outliers = values[(values < lower_fence) | (values > upper_fence)]
            sampled_outliers = outliers
            if len(sampled_outliers) > max_outliers:
                sampled_outliers = sampled_outliers.iloc[
                    np.linspace(0, len(sampled_outliers) - 1, max_outliers, dtype=int)
                ]
            label = str(column) if group is None else f"C{group} · {column}"
            rows.append({
                "label": label,
                "group": json_safe(group),
                "feature": str(column),
                "min": float(inliers.min()) if not inliers.empty else float(values.min()),
                "q1": q1,
                "median": median,
                "q3": q3,
                "max": float(inliers.max()) if not inliers.empty else float(values.max()),
                "outlier_count": int(len(outliers)),
                "outliers": [float(value) for value in sampled_outliers.tolist()],
            })
    return rows
