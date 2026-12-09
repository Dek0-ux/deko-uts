from __future__ import annotations

from .common import money, thousands

def build_recommendations(w):
    r = w.get("results") or {}
    clean = w.get("clean")
    cols = w.get("columns", {})
    recs = []
    if r.get("top_products"):
        p = r["top_products"][0]
        share = ""
        if r.get("net_sales") and p.get("sales"):
            share = f" Kontribusi sekitar {p['sales']/r['net_sales']*100:.1f}% dari total net sales."
        recs.append({"priority":"Tinjau","title":"Evaluasi produk dengan penjualan tertinggi",
          "evidence":f"Produk teratas berdasarkan nilai penjualan tercatat: {p.get('product')} ({money(p.get('sales'))}).{share}",
          "action":"Periksa ketersediaan stok dan margin sebelum menentukan prioritas promosi.",
          "kpi":"Stock-out rate, net sales, gross margin","basis":"Agregasi penjualan produk dari data bersih"})
    if r.get("category_sales") and len(r["category_sales"]) >= 2:
        top_cat, second_cat = r["category_sales"][0], r["category_sales"][1]
        recs.append({"priority":"Tinjau","title":"Fokuskan assortmen pada kategori unggulan",
          "evidence":f"Kategori {top_cat.get('category')} memimpin ({money(top_cat.get('sales'))}), disusul {second_cat.get('category')} ({money(second_cat.get('sales'))}).",
          "action":"Alokasikan ruang rak dan anggaran pembelian ke kategori dengan kontribusi terbesar; tinjau kategori berkontribusi rendah.",
          "kpi":"Sales per kategori, inventory turnover","basis":"Agregasi kategori dari data bersih"})
    if w.get("rules") is not None and not w["rules"].empty:
        top = w["rules"].iloc[0]
        recs.append({"priority":"Peluang","title":"Uji cross-selling berdasarkan association rules",
          "evidence":f"Terdapat {len(w['rules'])} association rules. Rule terkuat: {top.get('antecedents_text')} → {top.get('consequents_text')} (lift {top.get('lift'):.2f}, confidence {top.get('confidence'):.0%}).",
          "action":"Uji bundling terbatas dan bandingkan hasil dengan kelompok kontrol.",
          "kpi":"Attach rate, basket value, conversion rate","basis":"Hasil Apriori aktual"})
    if w.get("cluster_profile") is not None and not w["cluster_profile"].empty:
        prof = w["cluster_profile"]
        best = prof.loc[prof["Monetary_Mean"].idxmax()] if "Monetary_Mean" in prof else None
        detail = f" Cluster dengan nilai rata-rata tertinggi: C{int(best['Cluster'])} ({money(best['Monetary_Mean'])}, {int(best['Customer_Count'])} pelanggan)." if best is not None else ""
        recs.append({"priority":"Peluang","title":"Rancang komunikasi per segmen pelanggan",
          "evidence":f"Segmentasi menghasilkan {len(prof)} cluster.{detail}",
          "action":"Sesuaikan kampanye dengan profil RFM tiap cluster dan evaluasi retensi.",
          "kpi":"Repeat purchase rate, retention rate","basis":"Profil RFM dan hasil K-Means aktual"})
    if clean is not None and cols.get("payment"):
        c = cols["payment"]
        top_pay = clean[c].dropna().value_counts()
        if len(top_pay):
            pct = top_pay.iloc[0] / max(top_pay.sum(), 1) * 100
            recs.append({"priority":"Tinjau","title":"Optimalkan kanal pembayaran populer",
              "evidence":f"Metode pembayaran {top_pay.index[0]} dipakai pada {pct:.1f}% baris transaksi bersih ({thousands(top_pay.iloc[0])} baris).",
              "action":"Negosiasikan biaya transaksi dan pastikan ketersediaan kanal tersebut di seluruh kasir.",
              "kpi":"Payment success rate, MDR cost","basis":"Distribusi metode pembayaran dari data bersih"})
    if w.get("validation_audit"):
        high = [a for a in w["validation_audit"] if a.get("severity") == "Tinggi" and a.get("count", 0) > 0]
        if high:
            recs.append({"priority":"Perbaikan","title":"Perbaiki kualitas data sebelum pelaporan final",
              "evidence":f"{len(high)} pemeriksaan audit tingkat tinggi masih menemukan masalah, contoh: {high[0].get('check')} ({thousands(high[0].get('count'))} temuan).",
              "action":"Perbaiki proses pencatatan di sumber sistem dan jalankan ulang preprocessing setelah perbaikan.",
              "kpi":"Missing rate, invalid value rate","basis":"Hasil validasi dan audit data"})
    if not recs:
        recs.append({"priority":"Menunggu hasil","title":"Lengkapi analisis sebelum menyimpulkan strategi",
          "evidence":"Belum ada hasil algoritma yang cukup untuk rekomendasi lintas-proses.",
          "action":"Jalankan Apriori dan K-Means setelah preprocessing dan validasi selesai.",
          "kpi":"Status proses dan kelengkapan analisis","basis":"Status sistem"})
    return recs
