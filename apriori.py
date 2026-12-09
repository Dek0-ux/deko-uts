from __future__ import annotations

import pandas as pd

from .common import thousands
from .recommendations import build_recommendations

def _apriori_fallback(matrix, min_support, max_len=4):
    """Pure pandas Apriori used when mlxtend is unavailable."""
    from itertools import combinations
    freq = []
    # Level 1
    single = matrix.mean()
    current = {frozenset([c]): float(v) for c, v in single.items() if v >= min_support}
    freq.extend((k, v) for k, v in current.items())
    prev = list(current.keys())
    size = 2
    while prev and size <= max_len:
        candidates = {}
        prev_set = set(prev)
        for a, b in combinations(sorted(prev, key=lambda x: sorted(x)), 2):
            union = a | b
            if len(union) != size or union in candidates: continue
            if all(frozenset(sub) in prev_set for sub in combinations(union, size - 1)):
                candidates[union] = None
        nxt = []
        for union in candidates:
            mask = matrix[list(union)].all(axis=1)
            support = float(mask.mean())
            if support >= min_support:
                nxt.append(union)
                freq.append((union, support))
        prev = nxt
        size += 1
    if not freq:
        return pd.DataFrame(columns=["itemsets", "support"])
    return pd.DataFrame([{"itemsets": k, "support": v} for k, v in freq])

def _rules_fallback(itemsets, min_confidence):
    """Association rules from frequent itemsets without mlxtend."""
    from itertools import combinations
    sup = {frozenset(r["itemsets"]): float(r["support"]) for _, r in itemsets.iterrows()}
    rows = []
    for itemset, support in sup.items():
        if len(itemset) < 2: continue
        items = sorted(itemset)
        for r in range(1, len(items)):
            for ante in combinations(items, r):
                a = frozenset(ante); c = itemset - a
                if not c: continue
                sa, sc = sup.get(a), sup.get(c)
                if not sa or not sc: continue
                confidence = support / sa
                if confidence >= min_confidence:
                    rows.append({"antecedents": a, "consequents": c, "support": support,
                                 "confidence": confidence, "lift": confidence / sc})
    return pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=["antecedents", "consequents", "support", "confidence", "lift"])

def run_apriori(w, min_support=0.02, min_confidence=0.3):
    """Run Apriori with mlxtend when available, fallback engine otherwise.

    Empty results trigger an automatic threshold relaxation (documented) so the
    process always produces actionable output instead of a silent dead end.
    """
    engine = "mlxtend"
    try:
        from mlxtend.frequent_patterns import apriori, association_rules
    except Exception:
        apriori, association_rules = None, None
        engine = "fallback-pandas"
    df = w.get("clean")
    cols = w.get("columns", {})
    tx, prod = cols.get("transaction"), cols.get("product")
    if df is None or not tx or not prod:
        raise ValueError("Apriori memerlukan kolom transaksi dan nama produk yang dapat dipetakan.")
    tmp = df[[tx, prod]].dropna().drop_duplicates()
    if tmp[tx].nunique() < 2: raise ValueError("Jumlah transaksi valid terlalu sedikit untuk Apriori.")
    matrix = pd.crosstab(tmp[tx], tmp[prod]).gt(0)
    if matrix.shape[1] < 2: raise ValueError("Diperlukan sedikitnya dua produk unik untuk Apriori.")
    if not 0 < min_support <= 1 or not 0 < min_confidence <= 1:
        raise ValueError("Support dan confidence harus berada di rentang (0, 1].")
    notes = []
    used_support, used_confidence = min_support, min_confidence
    if engine == "mlxtend":
        itemsets = apriori(matrix, min_support=used_support, use_colnames=True, max_len=4)
    else:
        itemsets = _apriori_fallback(matrix, used_support)
    # Relax support automatically if nothing is found.
    relaxed_to_floor = False
    for _ in range(6):
        if not itemsets.empty: break
        if used_support <= 0.001:
            relaxed_to_floor = True
            break
        used_support = max(0.001, round(used_support / 2, 5))
        notes.append(f"Support diturunkan otomatis ke {used_support} karena tidak ada itemset pada ambang sebelumnya.")
        itemsets = apriori(matrix, min_support=used_support, use_colnames=True, max_len=4) if engine == "mlxtend" else _apriori_fallback(matrix, used_support)
    if not itemsets.empty and used_support != min_support:
        notes.append(f"Ambang support terpakai akhir: {used_support} (setara {thousands(round(used_support * matrix.shape[0]))} transaksi). Nilai awal yang disarankan sistem: {w.get('apriori_ready', {}).get('suggested_support', '—')}.")
    if relaxed_to_floor or itemsets.empty:
        notes.append(f"Tidak ada itemset frequent bahkan pada support 0.001. Periksa kolom produk/transaksi; nilai yang disarankan sistem untuk dataset ini: {w.get('apriori_ready', {}).get('suggested_support', '0.01')}.")
    if itemsets.empty:
        w["itemsets"] = pd.DataFrame(columns=["support", "itemsets", "items"])
        w["rules"] = pd.DataFrame(columns=["antecedents", "consequents", "support", "confidence", "lift",
                                           "antecedents_text", "consequents_text"])
    else:
        itemsets["items"] = itemsets["itemsets"].map(lambda x: " + ".join(sorted(map(str, x))))
        if engine == "mlxtend":
            rules = association_rules(itemsets, metric="confidence", min_threshold=used_confidence) if len(itemsets) else pd.DataFrame()
        else:
            rules = _rules_fallback(itemsets, used_confidence)
        if rules.empty and len(itemsets):
            for _ in range(3):
                if used_confidence <= 0.05: break
                used_confidence = round(used_confidence / 2, 4)
                notes.append(f"Confidence diturunkan otomatis ke {used_confidence} karena tidak ada rule pada ambang sebelumnya.")
                rules = association_rules(itemsets, metric="confidence", min_threshold=used_confidence) if engine == "mlxtend" else _rules_fallback(itemsets, used_confidence)
                if not rules.empty: break
        if rules.empty and len(itemsets):
            max_len_found = int(itemsets["itemsets"].map(len).max())
            if max_len_found < 2:
                notes.append("Tidak ada association rule yang bisa dibentuk: semua frequent itemset bertingkat 1 (satu produk). Turunkan minimum support agar itemset gabungan (≥2 produk) ditemukan.")
            else:
                notes.append("Itemset gabungan ditemukan, tetapi belum ada yang mencapai confidence minimum. Turunkan minimum confidence untuk melihat kandidat aturan.")
        if not rules.empty:
            rules["antecedents_text"] = rules["antecedents"].map(lambda x: " + ".join(sorted(map(str, x))))
            rules["consequents_text"] = rules["consequents"].map(lambda x: " + ".join(sorted(map(str, x))))
            rules = rules.sort_values(["lift","confidence","support"], ascending=False)
        w["rules"] = rules
        w["itemsets"] = itemsets.sort_values("support", ascending=False)
    w["status"]["apriori"] = "success"
    w["apriori_meta"] = {"min_support": used_support, "requested_support": min_support,
        "min_confidence": used_confidence, "requested_confidence": min_confidence,
        "transactions": int(matrix.shape[0]), "products": int(matrix.shape[1]),
        "engine": engine, "notes": notes,
        "support_absolute": int(round(used_support * matrix.shape[0])),
        "confidence_pct": round(used_confidence * 100, 1)}
    w.setdefault("predictions", {}).pop("apriori_basket", None)
    w["recommendations"] = build_recommendations(w)
    return {"itemsets": len(w["itemsets"]), "rules": len(w["rules"]), "meta": w["apriori_meta"]}
