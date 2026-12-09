"""Prediction helpers that stay aligned with each analysis algorithm."""
from __future__ import annotations

import numpy as np
import pandas as pd


PREDICTION_METHODS = ("Tren linear", "Rata-rata bergerak 3 bulan")


def recommend_from_basket(rules, basket, limit=5):
    """Recommend rule consequents when their antecedents are in a basket."""
    columns = ["product", "trigger", "support", "confidence", "lift"]
    if not isinstance(rules, pd.DataFrame) or rules.empty:
        return pd.DataFrame(columns=columns)
    if not basket:
        raise ValueError("Pilih minimal satu produk sebagai isi basket.")
    if limit < 1:
        raise ValueError("Jumlah rekomendasi harus lebih besar dari nol.")
    required = {"antecedents", "consequents", "support", "confidence", "lift"}
    if not required.issubset(rules.columns):
        raise ValueError("Association rules tidak memiliki kolom yang diperlukan.")

    basket_items = {str(item) for item in basket}
    recommendations = []
    for rule in rules.to_dict("records"):
        antecedents = {str(item) for item in rule["antecedents"]}
        if not antecedents or not antecedents.issubset(basket_items):
            continue
        consequents = {str(item) for item in rule["consequents"]} - basket_items
        for product in consequents:
            recommendations.append({
                "product": product,
                "trigger": " + ".join(sorted(antecedents)),
                "support": float(rule["support"]),
                "confidence": float(rule["confidence"]),
                "lift": float(rule["lift"]),
            })

    if not recommendations:
        return pd.DataFrame(columns=columns)
    ranked = pd.DataFrame(recommendations).sort_values(
        ["lift", "confidence", "support"],
        ascending=False,
    )
    return ranked.drop_duplicates("product", keep="first").head(limit).reset_index(drop=True)


def predict_customer_segment(model_artifact, recency, frequency, monetary):
    """Assign a new RFM profile to one of the fitted K-Means clusters."""
    if not model_artifact:
        raise ValueError("Jalankan K-Means terlebih dahulu sebelum memprediksi segmen.")
    features = model_artifact["features"]
    values = {
        "Recency": float(recency),
        "Frequency": float(frequency),
        "Monetary": float(monetary),
    }
    if any(not np.isfinite(values[feature]) or values[feature] < 0 for feature in features):
        raise ValueError("Nilai RFM harus berupa angka terbatas dan tidak negatif.")
    if "Frequency" in features and not values["Frequency"].is_integer():
        raise ValueError("Frequency harus berupa jumlah transaksi bilangan bulat.")
    if "Recency" in features and not values["Recency"].is_integer():
        raise ValueError("Recency harus berupa jumlah hari bilangan bulat.")

    profile = pd.DataFrame([{feature: values[feature] for feature in features}])
    for feature in model_artifact["log_features"]:
        profile[feature] = np.log1p(profile[feature])
    scaled = model_artifact["scaler"].transform(profile)
    cluster = model_artifact["estimator"].predict(scaled)[0]
    return int(cluster)


def monthly_target_series(frame, columns, target, regions=None):
    """Aggregate a selected BI target to a complete monthly time series."""
    date_col = columns.get("date")
    if not date_col or date_col not in frame:
        raise ValueError("Forecast membutuhkan kolom tanggal yang valid.")
    data = frame.copy()
    data["_forecast_date"] = pd.to_datetime(data[date_col], errors="coerce")
    data = data.dropna(subset=["_forecast_date"])
    if data.empty:
        raise ValueError("Tidak ada tanggal valid untuk membentuk histori bulanan.")

    region_col = columns.get("region")
    if regions and (not region_col or region_col not in data):
        raise ValueError("Filter wilayah dipilih tetapi kolom wilayah tidak tersedia.")
    if regions:
        data = data.loc[data[region_col].astype(str).isin({str(region) for region in regions})]
    if data.empty:
        raise ValueError("Tidak ada data untuk wilayah yang dipilih.")
    data["_forecast_month"] = data["_forecast_date"].dt.to_period("M")

    if target == "Penjualan bersih":
        total_col = columns.get("total")
        quantity_col = columns.get("quantity")
        price_col = columns.get("price")
        if total_col and total_col in data:
            values = pd.to_numeric(data[total_col], errors="coerce")
            if quantity_col and quantity_col in data:
                values = values.where(pd.to_numeric(data[quantity_col], errors="coerce") > 0)
            if price_col and price_col in data:
                values = values.where(pd.to_numeric(data[price_col], errors="coerce") > 0)
        elif quantity_col and price_col and quantity_col in data and price_col in data:
            values = (
                pd.to_numeric(data[quantity_col], errors="coerce")
                * pd.to_numeric(data[price_col], errors="coerce")
            )
        else:
            raise ValueError("Forecast penjualan membutuhkan kolom total atau quantity dan price.")
        data["_forecast_value"] = values
        monthly = data.groupby("_forecast_month")["_forecast_value"].sum(min_count=1)
    elif target == "Jumlah transaksi":
        transaction_col = columns.get("transaction")
        if not transaction_col or transaction_col not in data:
            raise ValueError("Forecast transaksi membutuhkan kolom ID transaksi.")
        monthly = data.groupby("_forecast_month")[transaction_col].nunique()
    elif target == "Unit terjual":
        quantity_col = columns.get("quantity")
        if not quantity_col or quantity_col not in data:
            raise ValueError("Forecast unit membutuhkan kolom quantity.")
        data["_forecast_value"] = pd.to_numeric(data[quantity_col], errors="coerce")
        monthly = data.groupby("_forecast_month")["_forecast_value"].sum(min_count=1)
    else:
        raise ValueError(f"Target forecast tidak dikenal: {target}")

    if monthly.empty:
        raise ValueError("Tidak ada nilai bulanan untuk target yang dipilih.")
    months = pd.period_range(monthly.index.min(), monthly.index.max(), freq="M")
    monthly = monthly.reindex(months, fill_value=0).astype(float)
    if not np.isfinite(monthly.to_numpy()).all():
        raise ValueError("Histori target memiliki nilai kosong atau tidak terbatas; periksa data terlebih dahulu.")
    monthly.name = target
    return monthly


def forecast_monthly_series(history, horizon=12, method="Tren linear"):
    """Forecast 1–12 monthly values with a transparent baseline method."""
    if not isinstance(history, pd.Series) or history.empty:
        raise ValueError("Histori forecast bulanan kosong.")
    try:
        horizon_value = float(horizon)
    except (TypeError, ValueError) as exc:
        raise ValueError("Horizon forecast harus berupa bilangan bulat.") from exc
    if not np.isfinite(horizon_value) or not horizon_value.is_integer():
        raise ValueError("Horizon forecast harus berupa bilangan bulat.")
    horizon = int(horizon_value)
    if not 1 <= horizon <= 12:
        raise ValueError("Horizon forecast harus antara 1 dan 12 bulan.")
    if method not in PREDICTION_METHODS:
        raise ValueError(f"Metode forecast tidak dikenal: {method}")

    series = pd.to_numeric(history, errors="coerce").sort_index()
    if not isinstance(series.index, pd.PeriodIndex):
        series.index = pd.PeriodIndex(series.index, freq="M")
    if series.index.has_duplicates:
        raise ValueError("Histori hanya boleh memiliki satu nilai untuk setiap bulan.")
    if len(series) < 3:
        raise ValueError("Forecast memerlukan minimal tiga bulan histori.")
    if not np.isfinite(series.to_numpy()).all():
        raise ValueError("Histori forecast memiliki nilai kosong atau tidak terbatas.")

    if method == "Tren linear":
        x = np.arange(len(series), dtype=float)
        slope, intercept = np.polyfit(x, series.to_numpy(dtype=float), 1)
        future_x = np.arange(len(series), len(series) + horizon, dtype=float)
        predicted = slope * future_x + intercept
    else:
        predicted = np.repeat(series.iloc[-3:].mean(), horizon)
    predicted = np.maximum(predicted, 0)
    future_months = pd.period_range(series.index[-1] + 1, periods=horizon, freq="M")
    return pd.DataFrame({
        "month": future_months.astype(str),
        "forecast": predicted.astype(float),
    })
