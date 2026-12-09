"""Plotly figures shared by the Streamlit modules."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


NAVY = "#0b1020"
PANEL = "#131d31"
CYAN = "#22d3ee"
TEAL = "#14b8a6"
BLUE = "#3b82f6"
PALETTE = [CYAN, BLUE, TEAL, "#8b5cf6", "#f59e0b", "#f87171", "#34d399"]


def _style(fig, height=360):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.44)",
        font={"family": "Inter, Segoe UI, sans-serif", "color": "#cbd5e1", "size": 11},
        title={"font": {"size": 14, "color": "#f8fafc"}, "x": 0.02, "xanchor": "left"},
        height=height,
        autosize=True,
        margin={"l": 22, "r": 20, "t": 48, "b": 34},
        colorway=PALETTE,
        legend={"font": {"size": 10}, "bgcolor": "rgba(0,0,0,0)"},
        hoverlabel={"bgcolor": PANEL, "bordercolor": CYAN, "font": {"color": "#f8fafc"}},
    )
    fig.update_xaxes(
        showgrid=False,
        zerolinecolor="rgba(148,163,184,0.16)",
        tickfont={"size": 10, "color": "#94a3b8"},
        title_font={"size": 10, "color": "#94a3b8"},
    )
    fig.update_yaxes(
        gridcolor="rgba(148,163,184,0.1)",
        zerolinecolor="rgba(148,163,184,0.16)",
        tickfont={"size": 10, "color": "#94a3b8"},
        title_font={"size": 10, "color": "#94a3b8"},
    )
    return fig


def missing_values_figure(profile):
    rows = (profile or {}).get("column_profile", [])
    frame = pd.DataFrame(rows)
    if frame.empty or not (frame["missing"] > 0).any():
        return None
    frame = frame.loc[frame["missing"] > 0].sort_values("missing").tail(20)
    fig = px.bar(
        frame, x="missing", y="column", orientation="h",
        color="missing", color_continuous_scale=["#1d4ed8", CYAN],
        title="Missing values per kolom",
        labels={"missing": "Jumlah nilai kosong", "column": "Kolom"},
        hover_data={"missing_pct": ":.2f%"},
    )
    return _style(fig, max(320, 28 * len(frame)))


def distribution_figure(frame, column, bins=32):
    if frame is None or column not in frame or not pd.api.types.is_numeric_dtype(frame[column]):
        return None
    values = pd.to_numeric(frame[column], errors="coerce").dropna()
    if values.empty:
        return None
    fig = px.histogram(
        x=values, nbins=min(bins, max(8, int(np.sqrt(len(values))))),
        title=f"Distribusi · {column}", labels={"x": str(column), "y": "Jumlah"},
        color_discrete_sequence=[CYAN],
    )
    fig.add_vline(x=float(values.median()), line_dash="dash", line_color=TEAL,
                  annotation_text=f"Median {values.median():,.2f}")
    return _style(fig, 320)


def correlation_figure(frame):
    if frame is None:
        return None
    numeric = frame.select_dtypes(include=np.number)
    if numeric.shape[1] < 2:
        return None
    corr = numeric.corr(numeric_only=True)
    fig = px.imshow(
        corr, text_auto=".2f",
        color_continuous_scale=["#2563eb", "#0f172a", "#14b8a6"],
        zmin=-1, zmax=1,
        title="Matriks korelasi fitur numerik", aspect="auto",
    )
    return _style(fig, max(380, 44 * len(corr.columns)))


def boxplot_figure(frame, column, group=None):
    if frame is None or column not in frame:
        return None
    data = frame
    if group and group in frame:
        data = frame[[group, column]].dropna()
        if data.empty:
            return None
        fig = px.box(
            data, x=group, y=column, color=group, points="outliers",
            title=f"Distribusi {column} per {group}",
            labels={group: str(group), column: str(column)},
        )
    else:
        values = pd.to_numeric(frame[column], errors="coerce").dropna()
        if values.empty:
            return None
        fig = px.box(
            x=values, points="outliers", title=f"Boxplot · {column}",
            labels={"x": str(column)},
        )
    return _style(fig, 340)


def rows_flow_figure(log):
    if not log:
        return None
    frame = pd.DataFrame(log)
    if frame.empty:
        return None
    frame["step"] = frame["step"].astype(str).str.slice(0, 38)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=frame["step"], y=frame["before"], name="Sebelum",
        mode="lines+markers", line={"color": BLUE},
    ))
    fig.add_trace(go.Scatter(
        x=frame["step"], y=frame["after"], name="Sesudah",
        mode="lines+markers", line={"color": TEAL},
    ))
    fig.update_layout(title="Alur jumlah baris preprocessing", xaxis_title="Tahap", yaxis_title="Baris")
    fig.update_xaxes(tickangle=-25)
    return _style(fig, 390)


def audit_severity_figure(audit):
    frame = pd.DataFrame(audit or [])
    if frame.empty or "severity" not in frame or "count" not in frame:
        return None
    summary = frame.groupby("severity", as_index=False)["count"].sum()
    summary = summary.loc[summary["count"] > 0]
    if summary.empty:
        return None
    fig = px.bar(
        summary, x="count", y="severity", orientation="h", color="severity",
        title="Temuan audit menurut tingkat keparahan",
        labels={"count": "Jumlah temuan", "severity": "Keparahan"},
        color_discrete_map={"Tinggi": "#fb7185", "Sedang": "#fbbf24", "Info": "#60a5fa"},
    )
    return _style(fig, 300)


def bar_figure(frame, x, y, title, horizontal=False, color=None):
    if frame is None or frame.empty or x not in frame or y not in frame:
        return None
    if horizontal:
        fig = px.bar(frame, x=y, y=x, orientation="h", color=color, title=title,
                     labels={x: str(x), y: "Penjualan (Rp)" if y == "sales" else str(y)},
                     color_discrete_sequence=PALETTE)
    else:
        fig = px.bar(frame, x=x, y=y, color=color, title=title,
                     labels={x: str(x), y: "Penjualan (Rp)" if y == "sales" else str(y)},
                     color_discrete_sequence=PALETTE)
    if y == "sales":
        if horizontal:
            fig.update_xaxes(tickprefix="Rp ", tickformat="~s")
        else:
            fig.update_yaxes(tickprefix="Rp ", tickformat="~s")
        fig.update_traces(
            hovertemplate="%{y}<br>Rp %{x:,.0f}<extra></extra>" if horizontal
            else "%{x}<br>Rp %{y:,.0f}<extra></extra>"
        )
    return _style(fig, max(330, 30 * len(frame)) if horizontal else 360)


def line_figure(frame, x, y, title):
    if frame is None or frame.empty or x not in frame or y not in frame:
        return None
    fig = px.line(
        frame, x=x, y=y, markers=True, title=title,
        labels={x: "Bulan" if x == "month" else str(x),
                y: "Penjualan (Rp)" if y == "sales" else str(y)},
    )
    fig.update_traces(line={"color": CYAN, "width": 3}, marker={"size": 7})
    if y == "sales":
        fig.update_yaxes(tickprefix="Rp ", tickformat="~s")
        fig.update_traces(hovertemplate="%{x}<br>Rp %{y:,.0f}<extra></extra>")
    return _style(fig, 360)


def forecast_figure(history, forecast, target_label):
    if history is None or history.empty or forecast is None or forecast.empty:
        return None
    fig = go.Figure()
    history_x = history.index.astype(str).tolist()
    forecast_x = [history_x[-1]] + forecast["month"].astype(str).tolist()
    forecast_y = [float(history.iloc[-1])] + forecast["forecast"].astype(float).tolist()
    fig.add_trace(go.Scatter(
        x=history_x,
        y=history.astype(float),
        name="Histori",
        mode="lines+markers",
        line={"color": BLUE, "width": 2},
        hovertemplate="%{x}<br>Rp %{y:,.0f}<extra>Histori</extra>",
    ))
    fig.add_trace(go.Scatter(
        x=forecast_x,
        y=forecast_y,
        name="Forecast",
        mode="lines+markers",
        line={"color": CYAN, "width": 3, "dash": "dash"},
        hovertemplate="%{x}<br>Rp %{y:,.0f}<extra>Forecast</extra>",
    ))
    fig.update_layout(
        title=f"{target_label} · aktual vs forecast bulanan",
        xaxis_title="Bulan",
        yaxis_title=target_label,
    )
    if target_label == "Penjualan bersih":
        fig.update_yaxes(tickprefix="Rp ", tickformat="~s")
    else:
        fig.data[0].hovertemplate = "%{x}<br>%{y:,.2f}<extra>Histori</extra>"
        fig.data[1].hovertemplate = "%{x}<br>%{y:,.2f}<extra>Forecast</extra>"
    return _style(fig, 400)


def doughnut_figure(frame, names, values, title, color=None):
    if frame is None or frame.empty or names not in frame or values not in frame:
        return None
    fig = px.pie(
        frame, names=names, values=values, hole=0.66, color=color, title=title,
        color_discrete_sequence=PALETTE,
    )
    fig.update_traces(
        textinfo="percent",
        textposition="inside",
        textfont={"size": 11, "color": "#f8fafc"},
        hovertemplate="%{label}<br>%{percent} (%{value})<extra></extra>",
        marker={"line": {"color": NAVY, "width": 2}},
    )
    return _style(fig, 350)


def itemsets_figure(itemsets):
    if itemsets is None or itemsets.empty:
        return None
    data = itemsets.head(15).copy()
    if "items" not in data:
        return None
    fig = px.bar(
        data.iloc[::-1], x="support", y="items", orientation="h",
        title="Frequent itemsets · support tertinggi",
        labels={"items": "Itemset", "support": "Support"},
        hover_data={"support": ":.2%"},
        color_discrete_sequence=[BLUE],
    )
    return _style(fig, max(350, 28 * len(data)))


def rules_scatter_figure(rules):
    if rules is None or rules.empty:
        return None
    required = {"support", "confidence", "lift"}
    if not required.issubset(rules.columns):
        return None
    data = rules.head(500).copy()
    labels = data.get("antecedents_text", pd.Series("", index=data.index)).astype(str)
    labels += " → " + data.get("consequents_text", pd.Series("", index=data.index)).astype(str)
    fig = px.scatter(
        data.assign(_rule_label=labels), x="support", y="confidence", size="lift", color="lift",
        hover_name="_rule_label", color_continuous_scale="Tealgrn",
        title="Association rules · support vs confidence",
        labels={"support": "Support", "confidence": "Confidence", "lift": "Lift"},
    )
    return _style(fig, 390)


def kmeans_evaluation_figure(scores):
    frame = pd.DataFrame(scores or [])
    if frame.empty:
        return None
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(
        x=frame["k"], y=frame["inertia"], name="Inertia",
        mode="lines+markers", line={"color": BLUE},
    ), secondary_y=False)
    if "silhouette" in frame and frame["silhouette"].notna().any():
        fig.add_trace(go.Bar(
            x=frame["k"], y=frame["silhouette"], name="Silhouette",
            marker_color=TEAL, opacity=0.45,
        ), secondary_y=True)
    fig.update_layout(title="Evaluasi jumlah cluster · elbow & silhouette", xaxis_title="Jumlah cluster (k)")
    fig.update_yaxes(title_text="Inertia", secondary_y=False)
    fig.update_yaxes(title_text="Silhouette", secondary_y=True, range=[-1, 1])
    return _style(fig, 370)


def cluster_scatter_figure(rfm):
    if rfm is None or rfm.empty or not {"Frequency", "Monetary", "Cluster"}.issubset(rfm.columns):
        return None
    data = rfm.copy()
    if len(data) > 5000:
        data = data.sample(5000, random_state=42)
    fig = px.scatter(
        data, x="Frequency", y="Monetary", color="Cluster",
        hover_data=[column for column in ("Customer_ID", "Recency") if column in data],
        title="Segmentasi pelanggan · Frequency vs Monetary",
        labels={"Frequency": "Frequency", "Monetary": "Monetary", "Cluster": "Cluster"},
    )
    return _style(fig, 420)


def cluster_boxplot_figure(rfm, feature):
    if rfm is None or rfm.empty or feature not in rfm or "Cluster" not in rfm:
        return None
    fig = px.box(
        rfm, x="Cluster", y=feature, color="Cluster", points="outliers",
        title=f"Distribusi {feature} per cluster",
        labels={"Cluster": "Cluster", feature: feature},
    )
    return _style(fig, 340)
