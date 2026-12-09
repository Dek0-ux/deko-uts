from __future__ import annotations

import numpy as np
import pandas as pd

from .common import thousands

def build_validation_audit(raw, clean, cols):
    """Rule-based audit trail. Findings are recorded, never silently deleted."""
    rows = []
    def add(name, severity, before, after, note):
        rows.append({"check": name, "severity": severity, "count": int(before or 0),
                     "count_before": int(before or 0), "count_after": int(after or 0), "note": note})

    dup_before = int(raw.duplicated().sum())
    dup_after = int(clean.duplicated().sum())
    add("Baris duplikat identik", "Tinggi" if dup_before else "Info", dup_before, dup_after,
        "Duplikat identik dihapus pada data bersih; ID transaksi saja tidak dihapus.")

    for key in ["transaction", "customer", "product", "product_id"]:
        c = cols.get(key)
        if not c: continue
        b = int(raw[c].isna().sum()); a = int(clean[c].isna().sum())
        sev = "Tinggi" if (key in ("transaction", "product") and b) else ("Sedang" if b else "Info")
        add(f"Missing · {c}", sev, b, a,
            "Kolom inti transaksi/produk wajib terisi." if key in ("transaction", "product")
            else "Missing value dicatat, tidak diisi otomatis.")

    if cols.get("date"):
        c = cols["date"]
        parsed = pd.to_datetime(raw[c], errors="coerce")
        invalid = int((raw[c].notna() & parsed.isna()).sum())
        future = int((parsed > pd.Timestamp.now()).sum())
        clean_parsed = pd.to_datetime(clean[c], errors="coerce") if c in clean.columns else None
        invalid_after = int((clean[c].notna() & clean_parsed.isna()).sum()) if clean_parsed is not None else invalid
        add("Tanggal tidak valid", "Tinggi" if invalid else "Info", invalid, invalid_after,
            "Nilai tanggal yang gagal diparse ditandai untuk audit.")
        add("Tanggal di masa depan", "Sedang" if future else "Info", future, future,
            "Tanggal setelah waktu sistem saat ini perlu ditinjau.")

    for key, severity_bad, label in [("quantity", "Tinggi", "Quantity nol/negatif"),
                                     ("price", "Tinggi", "Unit price nol/negatif"),
                                     ("discount", "Sedang", "Diskon di luar rentang [0,1]")]:
        c = cols.get(key)
        if not c: continue
        s = pd.to_numeric(raw[c], errors="coerce")
        if key == "discount":
            frac = s.where(s <= 1, s / 100.0)
            bad = int((s.notna() & ~frac.between(0, 1)).sum())
        else:
            bad = int((s.notna() & (s <= 0)).sum())
        cs = pd.to_numeric(clean[c], errors="coerce")
        if key == "discount":
            cfrac = cs.where(cs <= 1, cs / 100.0)
            bad_after = int((cs.notna() & ~cfrac.between(0, 1)).sum())
        else:
            bad_after = int((cs.notna() & (cs <= 0)).sum())
        add(label, severity_bad if bad else "Info", bad, bad_after,
            "Nilai ditandai untuk audit; tidak otomatis dihapus.")

    q, p, d, t = cols.get("quantity"), cols.get("price"), cols.get("discount"), cols.get("total")
    if q and p and t:
        s = raw
        valid = pd.to_numeric(s[q], errors="coerce").notna() & pd.to_numeric(s[p], errors="coerce").notna()
        expected = pd.to_numeric(s[q], errors="coerce") * pd.to_numeric(s[p], errors="coerce")
        if d:
            disc = pd.to_numeric(s[d], errors="coerce")
            frac = disc.where(disc <= 1, disc / 100.0)
            expected = expected * (1 - frac)
        mismatch = int((valid & pd.to_numeric(s[t], errors="coerce").notna()
                        & ~np.isclose(pd.to_numeric(s[t], errors="coerce").astype(float), expected.astype(float),
                                      rtol=0.015, atol=1.0, equal_nan=False)).sum())
        cvalid = pd.to_numeric(clean[q], errors="coerce").notna() & pd.to_numeric(clean[p], errors="coerce").notna()
        cexpected = pd.to_numeric(clean[q], errors="coerce") * pd.to_numeric(clean[p], errors="coerce")
        if d:
            cdisc = pd.to_numeric(clean[d], errors="coerce")
            cfrac = cdisc.where(cdisc <= 1, cdisc / 100.0)
            cexpected = cexpected * (1 - cfrac)
        cmismatch = int((cvalid & pd.to_numeric(clean[t], errors="coerce").notna()
                         & ~np.isclose(pd.to_numeric(clean[t], errors="coerce").astype(float), cexpected.astype(float),
                                       rtol=0.015, atol=1.0, equal_nan=False)).sum())
        add("Line Total ≠ Quantity × Harga × (1−Diskon)", "Tinggi" if mismatch else "Info", mismatch, cmismatch,
            "Ketidakcocokan rumus ditandai; nilai asli dipertahankan untuk ditinjau.")
    return rows

def build_apriori_readiness(clean, cols):
    """Compute the exact numbers a user needs before running Apriori."""
    tx, prod = cols.get("transaction"), cols.get("product")
    if clean is None or not tx or not prod:
        return None
    tmp = clean[[tx, prod]].dropna().drop_duplicates()
    baskets = int(tmp[tx].nunique())
    products = int(tmp[prod].nunique())
    items_per = tmp.groupby(tx)[prod].nunique()
    avg_items = float(items_per.mean()) if baskets else 0.0
    max_items = int(items_per.max()) if baskets else 0
    rows = int(len(tmp))
    suggested_support = round(min(0.2, max(0.005, 3.0 / baskets)), 4) if baskets else 0.02
    return {"transactions": baskets, "products": products, "rows": rows,
            "avg_items": round(avg_items, 2), "max_items": max_items,
            "suggested_support": suggested_support, "suggested_confidence": 0.3,
            "support_note": f"≈ {thousands(round(suggested_support * baskets))} transaksi per itemset",
            "ready": baskets >= 2 and products >= 2}
