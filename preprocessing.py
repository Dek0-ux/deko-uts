from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .common import resolve_columns

def preprocess(
    df,
    impute_missing=False,
    numeric_strategy="median",
    categorical_strategy="mode",
):
    """Conservative, auditable cleaning. Source frame remains unchanged."""
    raw = df.copy(deep=True)
    out = df.copy(deep=True)
    cols = resolve_columns(out)
    log = []
    log.append({"step":"Salinan kerja","before":len(out),"after":len(out),
                "action":"Data_Raw tidak dimodifikasi; pembersihan dilakukan pada salinan."})

    # Normalize whitespace in string columns; preserve missing values.
    before = len(out)
    text_cols = out.select_dtypes(include=["object", "string"]).columns
    changed = 0
    for c in text_cols:
        old = out[c].copy()
        out[c] = out[c].map(lambda x: re.sub(r"\s+", " ", x.strip()) if isinstance(x, str) else x)
        changed += int((old.fillna("__NA__") != out[c].fillna("__NA__")).sum())
    log.append({"step":"Standardisasi spasi teks","before":before,"after":len(out),
                "action":f"Trim dan rapikan spasi pada kolom teks; {changed} nilai berubah."})

    # Case-normalize known categorical columns while retaining readable title case.
    for key in ["category", "region", "payment"]:
        c = cols.get(key)
        if c and c in out.columns:
            out[c] = out[c].map(lambda x: x.title() if isinstance(x, str) else x)
    log.append({"step":"Standardisasi kategori","before":len(out),"after":len(out),
                "action":"Normalisasi kapitalisasi pada kategori, wilayah, dan metode pembayaran yang terdeteksi."})

    # Parse date
    if cols["date"]:
        c = cols["date"]
        parsed = pd.to_datetime(out[c], errors="coerce", dayfirst=False)
        invalid = int((out[c].notna() & parsed.isna()).sum())
        out[c] = parsed
        log.append({"step":"Validasi tanggal","before":len(out),"after":len(out),
                    "action":f"Konversi tanggal; {invalid} nilai tanggal non-kosong gagal diparse."})

    # Numeric coercion
    for key in ["quantity", "price", "discount", "total"]:
        c = cols.get(key)
        if c:
            before_invalid = int((out[c].notna() & pd.to_numeric(out[c], errors="coerce").isna()).sum())
            out[c] = pd.to_numeric(out[c], errors="coerce")
            log.append({"step":f"Konversi numerik: {c}","before":len(out),"after":len(out),
                        "action":f"Konversi ke numerik; {before_invalid} nilai tidak dapat dikonversi menjadi angka."})

    # Drop only exact duplicate rows, not transaction IDs.
    duplicate_mask = out.duplicated(keep="first")
    duplicate_count = int(duplicate_mask.sum())
    out = out.loc[~duplicate_mask].copy()
    log.append({"step":"Hapus duplikasi identik","before":len(raw),"after":len(out),
                "action":f"Menghapus {duplicate_count} baris duplikat yang identik; tidak menghapus berdasarkan Transaction_ID saja."})

    # Remove rows only where core transaction/product identifiers are missing.
    required = [cols[k] for k in ["transaction", "product"] if cols.get(k)]
    if not required and cols.get("product_id"): required = [cols["product_id"]]
    if required:
        mask = out[required].notna().all(axis=1)
        removed = int((~mask).sum())
        out = out.loc[mask].copy()
        log.append({"step":"Validasi identitas transaksi/produk","before":len(raw)-duplicate_count,"after":len(out),
                    "action":f"Mengeluarkan {removed} baris tanpa identitas inti yang terdeteksi: {', '.join(map(str, required))}."})

    # Mark invalid numeric rows rather than silently deleting them.
    invalid_count = 0
    for key in ["quantity", "price"]:
        c = cols.get(key)
        if c:
            invalid_count += int((out[c].notna() & (out[c] <= 0)).sum())
    log.append({"step":"Audit nilai numerik","before":len(out),"after":len(out),
                "action":f"{invalid_count} kejadian Quantity/Unit Price nol atau negatif ditandai untuk audit; tidak otomatis dihapus."})

    if impute_missing:
        if numeric_strategy not in {"median", "mean"}:
            raise ValueError("Strategi imputasi numerik harus median atau mean.")
        if categorical_strategy != "mode":
            raise ValueError("Strategi imputasi kategori yang didukung saat ini adalah mode.")
        protected = {
            cols.get(key) for key in ("transaction", "customer", "product_id", "date")
            if cols.get(key)
        }
        numeric_columns = [
            column for column in out.select_dtypes(include=np.number).columns
            if column not in protected and out[column].isna().any()
        ]
        categorical_columns = [
            column for column in out.select_dtypes(include=["object", "string", "category"]).columns
            if column not in protected and out[column].isna().any()
        ]
        filled = 0
        for column in numeric_columns:
            series = pd.to_numeric(out[column], errors="coerce")
            fill_value = series.median() if numeric_strategy == "median" else series.mean()
            if pd.notna(fill_value):
                filled += int(out[column].isna().sum())
                out[column] = out[column].fillna(fill_value)
        for column in categorical_columns:
            modes = out[column].mode(dropna=True)
            if not modes.empty:
                filled += int(out[column].isna().sum())
                out[column] = out[column].fillna(modes.iloc[0])
        log.append({
            "step": "Imputasi missing values",
            "before": len(out),
            "after": len(out),
            "action": (
                f"Imputasi aktif: numerik={numeric_strategy}, kategori={categorical_strategy}; "
                f"{filled} nilai diisi. Kolom ID dan tanggal tidak diimputasi."
            ),
        })
    else:
        log.append({
            "step": "Imputasi missing values",
            "before": len(out),
            "after": len(out),
            "action": "Tidak dilakukan; missing values dipertahankan untuk transparansi audit.",
        })

    # Validate/recalculate line total only where all formula inputs are valid.
    q, p, d, t = cols["quantity"], cols["price"], cols["discount"], cols["total"]
    if q and p and t:
        valid = out[q].notna() & out[p].notna() & (out[q] > 0) & (out[p] > 0)
        if d:
            disc = out[d].copy()
            # Treat values >1 and <=100 as percent, but document it; preserve original values in raw.
            disc_fraction = disc.where(disc <= 1, disc / 100.0)
            valid &= disc_fraction.notna() & disc_fraction.between(0, 1)
            expected = out[q] * out[p] * (1 - disc_fraction)
        else:
            expected = out[q] * out[p]
        mismatch = valid & out[t].notna() & ~np.isclose(out[t].astype(float), expected.astype(float), rtol=0.015, atol=1.0, equal_nan=False)
        log.append({"step":"Validasi rumus Line Total","before":len(out),"after":len(out),
                    "action":f"{int(mismatch.sum())} nilai berbeda dari rumus estimasi pada baris dengan komponen valid. Nilai tidak ditimpa otomatis."})
    else:
        log.append({"step":"Validasi rumus Line Total","before":len(out),"after":len(out),
                    "action":"Tidak dilakukan: kolom Quantity, Unit Price, atau Line Total tidak terdeteksi."})

    return out.reset_index(drop=True), log, cols
