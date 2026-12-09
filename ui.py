"""Streamlit page renderers; analytical calculations live in sibling modules."""
from __future__ import annotations

import io
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from .apriori import run_apriori
from .common import (
    ALLOWED_EXTENSIONS,
    BASE_DIR,
    allowed,
    money,
    read_uploaded,
    thousands,
)
from .dashboard import calculate_analysis
from .export import build_excel_report, build_pdf_report
from .kmeans import run_kmeans
from .prediction import (
    PREDICTION_METHODS,
    forecast_monthly_series,
    monthly_target_series,
    predict_customer_segment,
    recommend_from_basket,
)
from .visualizations import (
    audit_severity_figure,
    bar_figure,
    boxplot_figure,
    cluster_boxplot_figure,
    cluster_scatter_figure,
    correlation_figure,
    distribution_figure,
    doughnut_figure,
    forecast_figure,
    itemsets_figure,
    kmeans_evaluation_figure,
    line_figure,
    missing_values_figure,
    rules_scatter_figure,
    rows_flow_figure,
)

LOGGER = logging.getLogger(__name__)

PAGE_META = {
    "overview": ("WORKSPACE", "Retail Intelligence", "Ringkasan kondisi workspace dan temuan berbasis dataset aktif."),
    "dataset": ("WORKSPACE", "Dataset Management", "Muat file transaksi dan periksa strukturnya sebelum analisis."),
    "eda": ("ANALYSIS", "Data Profiling & EDA", "Tinjau kelengkapan, distribusi, relasi, dan sinyal kualitas data."),
    "preprocessing": ("ANALYSIS", "Data Preprocessing", "Terapkan pembersihan transparan tanpa menimpa data sumber."),
    "validation": ("ANALYSIS", "Data Validation & Audit", "Periksa aturan bisnis dan jejak perubahan preprocessing."),
    "apriori": ("ANALYSIS", "Market Basket Analysis", "Temukan kombinasi produk dan association rules dari transaksi."),
    "segmentation": ("ANALYSIS", "Customer Segmentation", "Bangun fitur RFM dan evaluasi cluster pelanggan."),
    "bi": ("INTELLIGENCE", "Business Intelligence", "Jelajahi performa penjualan dengan filter yang tersedia."),
    "recommendations": ("INTELLIGENCE", "Business Recommendations", "Ubah hasil terukur menjadi tindakan yang diprioritaskan."),
    "reports": ("DELIVERY", "Reports & Export", "Siapkan workbook analisis dan laporan PDF ringkas."),
    "system": ("SYSTEM", "System Information", "Tinjau metodologi, batas operasional, dan privasi data."),
    "pengembang": ("SYSTEM", "Developer Profile", "Informasi pengembang, konteks akademik, dan teknologi aplikasi."),
}


def _show_plot(figure, empty_message="Belum tersedia untuk dataset ini."):
    if figure is None:
        st.info(empty_message)
    else:
        st.plotly_chart(figure, width="stretch", theme=None)


def _run_analysis(workspace, cache_key, options):
    workspace["cache_key"] = cache_key
    progress = st.progress(0, text="Menyiapkan dataset...")

    def update_progress(value, message):
        progress.progress(int(value * 100), text=message)

    try:
        with st.spinner("Menjalankan profiling, preprocessing, validasi, dan KPI..."):
            calculate_analysis(workspace, options, progress_callback=update_progress)
        st.success("Analisis data selesai.")
    except Exception as exc:
        LOGGER.exception("Initial dataset analysis failed")
        st.error(f"Analisis gagal: {exc}")
    finally:
        progress.empty()


def _metric_row(values):
    columns = st.columns(len(values))
    for column, (label, value, help_text) in zip(columns, values):
        column.metric(label, value, help=help_text)


def _status_chip(workspace):
    status = workspace.get("status", {})
    labels = {
        "eda": "Profiling", "preprocessing": "Preprocessing", "validation": "Audit",
        "apriori": "Apriori", "kmeans": "K-Means", "bi": "BI",
    }
    return " · ".join(f"{labels[key]}: {status.get(key, 'menunggu')}" for key in labels)


def _overview_analysis_metrics(workspace):
    itemsets = workspace.get("itemsets")
    rules = workspace.get("rules")
    apriori_ready = workspace.get("apriori_meta") is not None
    top_itemset = (
        itemsets.iloc[0]
        if apriori_ready and isinstance(itemsets, pd.DataFrame) and not itemsets.empty
        else None
    )
    top_rule = (
        rules.sort_values("lift", ascending=False).iloc[0]
        if apriori_ready and isinstance(rules, pd.DataFrame)
        and not rules.empty and "lift" in rules
        else None
    )
    itemset_text = str(top_itemset.get("items", "—")) if top_itemset is not None else "—"
    itemset_support = (
        f"Support {float(top_itemset['support']):.2%}"
        if top_itemset is not None and "support" in top_itemset
        else "Belum ada frequent itemset"
    )
    rule_text = (
        f"{top_rule.get('antecedents_text', '—')} → "
        f"{top_rule.get('consequents_text', '—')}"
        if top_rule is not None
        else "Belum ada association rule"
    )
    rule_lift = f"{float(top_rule['lift']):.2f}×" if top_rule is not None else "—"

    kmeans_meta = workspace.get("kmeans_meta") or {}
    chosen_k = kmeans_meta.get("chosen_k")
    chosen_score = next(
        (
            score.get("silhouette")
            for score in kmeans_meta.get("candidate_scores", [])
            if score.get("k") == chosen_k and score.get("silhouette") is not None
        ),
        None,
    )
    customers = kmeans_meta.get("total_customers")

    itemset_count = (
        thousands(len(itemsets))
        if apriori_ready and isinstance(itemsets, pd.DataFrame)
        else "—"
    )
    rule_count = (
        thousands(len(rules))
        if apriori_ready and isinstance(rules, pd.DataFrame)
        else "—"
    )
    return [
        (
            "Apriori · Frequent itemsets",
            itemset_count,
            itemset_text + " · " + itemset_support,
        ),
        (
            "Apriori · Association rules",
            rule_count,
            "Jumlah rule yang memenuhi confidence terpakai",
        ),
        ("Apriori · Lift rule tertinggi", rule_lift, rule_text),
        (
            "K-Means · Pelanggan tersementasi",
            thousands(customers) if customers is not None else "—",
            "Pelanggan yang masuk dalam hasil segmentasi RFM",
        ),
        (
            "K-Means · Cluster terpilih",
            str(chosen_k) if chosen_k is not None else "—",
            "Jumlah cluster hasil evaluasi K-Means",
        ),
        (
            "K-Means · Silhouette terpilih",
            f"{float(chosen_score):.3f}" if chosen_score is not None else "—",
            "Skor evaluasi pemisahan cluster; semakin tinggi semakin baik",
        ),
    ]


def _overview_business_metrics(workspace):
    results = workspace.get("results") or {}
    top_products = results.get("top_products") or []
    top_product = top_products[0] if top_products else {}
    top_product_name = top_product.get("product")
    top_product_sales = top_product.get("sales")

    return [
        (
            "Pendapatan bersih",
            money(results.get("net_sales")),
            "Total nilai penjualan dari baris transaksi yang valid",
        ),
        (
            "Transaksi",
            thousands(results.get("transactions")),
            "Jumlah transaksi unik pada dataset aktif",
        ),
        (
            "Pelanggan unik",
            thousands(results.get("customers")),
            "Jumlah pelanggan unik pada dataset aktif",
        ),
        (
            "Unit terjual",
            thousands(results.get("quantity_sold")),
            "Total kuantitas barang yang terjual",
        ),
        (
            "Rata-rata item/transaksi",
            thousands(results.get("basket_size")),
            "Rata-rata produk unik dalam setiap transaksi",
        ),
        (
            "Produk teratas",
            str(top_product_name) if top_product_name is not None else "—",
            (
                f"Penjualan {money(top_product_sales)}"
                if top_product_sales is not None
                else "Belum ada data penjualan produk"
            ),
        ),
    ]


def _render_page_header(page):
    section, title, description = PAGE_META[page]
    st.markdown(
        f'<header class="ri-page-header">'
        f'<div class="ri-breadcrumb"><span>RETAIL INTELLIGENCE</span> / '
        f'<span>{section}</span></div>'
        f'<h1 class="ri-page-title">{title}</h1>'
        f'<p class="ri-page-description">{description}</p>'
        f'</header>',
        unsafe_allow_html=True,
    )


def render_overview(workspace, _username):
    if workspace.get("clean") is None:
        with st.container(border=True):
            st.markdown(
                '<p class="ri-page-eyebrow">WORKSPACE STATUS</p>'
                '<h2 class="ri-empty-title">Mulai dengan sebuah dataset</h2>'
                '<p class="ri-empty-copy">Ringkasan eksekutif akan terisi dari file yang '
                'Anda muat. Unggah data transaksi untuk memulai profiling, validasi, '
                'dan analisis pelanggan.</p>',
                unsafe_allow_html=True,
            )
            if st.button(
                "Buka pengelolaan dataset",
                key="overview_open_dataset",
                icon=":material/upload_file:",
                type="primary",
            ):
                st.session_state["active_page"] = "dataset"
                st.rerun()
        st.markdown(
            '<div class="ri-feature-list">'
            '<div class="ri-feature"><span class="ri-feature-label">PROFILE</span>'
            '<span class="ri-feature-copy">Pahami kelengkapan, pencilan, dan distribusi.</span></div>'
            '<div class="ri-feature"><span class="ri-feature-label">DISCOVER</span>'
            '<span class="ri-feature-copy">Jelajahi basket, segmen pelanggan, dan penjualan.</span></div>'
            '<div class="ri-feature"><span class="ri-feature-label">DELIVER</span>'
            '<span class="ri-feature-copy">Ekspor temuan beserta konteks pendukungnya.</span></div>'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    st.caption(f"Dataset aktif: {workspace.get('source_name') or '—'}")
    st.caption(_status_chip(workspace))
    st.subheader("Ringkasan Bisnis")
    business_metrics = _overview_business_metrics(workspace)
    for start in (0, 3):
        columns = st.columns(3)
        for column, (label, value, help_text) in zip(
            columns, business_metrics[start:start + 3]
        ):
            column.metric(label, value, help=help_text)

    st.subheader("Hasil Analisis")
    metric_groups = _overview_analysis_metrics(workspace)
    for start in (0, 3):
        columns = st.columns(3)
        for column, (label, value, help_text) in zip(columns, metric_groups[start:start + 3]):
            column.metric(label, value, help=help_text)

    st.subheader("Market Basket Analysis · Apriori")
    apriori_meta = workspace.get("apriori_meta")
    if apriori_meta is None:
        with st.container(border=True):
            st.info("Hasil Apriori belum tersedia. Jalankan analisis untuk melihat itemset dan association rules.")
            if st.button("Buka Market Basket Analysis", key="overview_open_apriori", type="primary"):
                st.session_state["active_page"] = "apriori"
                st.rerun()
    else:
        st.caption(
            f"{thousands(apriori_meta.get('transactions', 0))} transaksi · "
            f"support {apriori_meta.get('min_support', 0):.3%} · "
            f"confidence {apriori_meta.get('min_confidence', 0):.1%}"
        )
        itemsets_col, rules_col = st.columns(2)
        with itemsets_col:
            with st.container(border=True):
                st.subheader("Frequent itemsets · support tertinggi")
                _show_plot(itemsets_figure(workspace.get("itemsets")))
        with rules_col:
            with st.container(border=True):
                st.subheader("Association rules · support vs confidence")
                _show_plot(rules_scatter_figure(workspace.get("rules")))
        rules = workspace.get("rules")
        if isinstance(rules, pd.DataFrame) and not rules.empty:
            st.subheader("Rule terkuat berdasarkan lift")
            st.dataframe(_display_frame(rules.head(5)), width="stretch", hide_index=True)

    st.subheader("Customer Segmentation · K-Means RFM")
    kmeans_meta = workspace.get("kmeans_meta")
    if not kmeans_meta:
        with st.container(border=True):
            st.info("Hasil segmentasi belum tersedia. Jalankan K-Means untuk membentuk cluster pelanggan.")
            if st.button("Buka Segmentasi Customer", key="overview_open_kmeans", type="primary"):
                st.session_state["active_page"] = "segmentation"
                st.rerun()
    else:
        st.caption(
            f"{thousands(kmeans_meta.get('total_customers', 0))} pelanggan · "
            f"k terpilih {kmeans_meta.get('chosen_k', '—')} · "
            f"fitur: {', '.join(kmeans_meta.get('features', []))}"
        )
        evaluation_col, profile_col = st.columns(2)
        with evaluation_col:
            with st.container(border=True):
                st.subheader("Evaluasi cluster · elbow & silhouette")
                _show_plot(kmeans_evaluation_figure(kmeans_meta.get("candidate_scores")))
        with profile_col:
            with st.container(border=True):
                st.subheader("Peta pelanggan · Frequency vs Monetary")
                _show_plot(cluster_scatter_figure(workspace.get("rfm")))
        cluster_profile = workspace.get("cluster_profile")
        if isinstance(cluster_profile, pd.DataFrame) and not cluster_profile.empty:
            count_col, monetary_col = st.columns(2)
            with count_col:
                with st.container(border=True):
                    st.subheader("Jumlah pelanggan per cluster")
                    _show_plot(bar_figure(
                        cluster_profile, "Cluster", "Customer_Count",
                        "Ukuran segmen pelanggan", color="Cluster",
                    ))
            with monetary_col:
                with st.container(border=True):
                    st.subheader("Monetary rata-rata per cluster")
                    _show_plot(bar_figure(
                        cluster_profile, "Cluster", "Monetary_Mean",
                        "Nilai belanja rata-rata segmen", color="Cluster",
                    ))
            st.dataframe(cluster_profile, width="stretch", hide_index=True)


def render_dataset(workspace, cache_key):
    source = st.radio(
        "Pilih sumber dataset",
        ("Dataset P8 yang sudah tersedia", "Upload dataset baru"),
        horizontal=True,
        key="dataset_source",
    )
    payload = None
    filename = None
    selected_sheet = None

    if source == "Dataset P8 yang sudah tersedia":
        sample_path = BASE_DIR / "P8. UTS_Business Intelligence.xlsx"
        if not sample_path.is_file():
            st.error(f"Dataset P8 tidak ditemukan: {sample_path.name}")
            return
        filename = sample_path.name
        try:
            payload = sample_path.read_bytes()
            sheet_names = pd.ExcelFile(io.BytesIO(payload)).sheet_names
        except Exception as exc:
            LOGGER.exception("Unable to inspect preloaded workbook")
            st.error(f"File Excel tidak dapat dibaca: {exc}")
            return
        if not sheet_names:
            st.error("Workbook tidak memiliki sheet.")
            return
        preferred = "Data_Raw" if "Data_Raw" in sheet_names else sheet_names[0]
        selected_sheet = st.selectbox(
            "Sheet yang akan dianalisis", sheet_names,
            index=sheet_names.index(preferred), key="preloaded_dataset_sheet",
        )
        load_label = "Muat dataset P8"
        st.caption("Menggunakan workbook P8 yang tersedia di folder aplikasi.")
    else:
        upload = st.file_uploader(
            "Pilih dataset baru", type=["csv", "xlsx", "xls"], key="dataset_upload",
        )
        if upload is not None:
            payload = upload.getvalue()
            filename = upload.name

    if payload is not None and filename is not None:
        if len(payload) > 100 * 1024 * 1024:
            st.error("File terlalu besar. Batas maksimum unggahan adalah 100 MB.")
            return
        if not allowed(filename):
            st.error(f"Format tidak didukung. Pilih salah satu: {', '.join(sorted(ALLOWED_EXTENSIONS))}.")
            return
        if source == "Upload dataset baru" and Path(filename).suffix.lower() != ".csv":
            try:
                sheet_names = pd.ExcelFile(io.BytesIO(payload)).sheet_names
            except Exception as exc:
                LOGGER.exception("Unable to inspect uploaded workbook")
                st.error(f"File Excel tidak dapat dibaca: {exc}")
                return
            if not sheet_names:
                st.error("Workbook tidak memiliki sheet.")
                return
            preferred = "Data_Raw" if "Data_Raw" in sheet_names else sheet_names[0]
            selected_sheet = st.selectbox(
                "Sheet yang akan dianalisis", sheet_names,
                index=sheet_names.index(preferred), key="dataset_sheet",
            )
        if st.button(
            load_label if source == "Dataset P8 yang sudah tersedia" else "Muat / ganti dataset",
            type="primary",
        ):
            try:
                frame, sheets, active_sheet = read_uploaded(
                    io.BytesIO(payload), filename, selected_sheet,
                )
                if frame.empty or frame.shape[1] == 0:
                    st.error("Dataset kosong atau tidak memiliki kolom.")
                else:
                    workspace.clear()
                    workspace.update({
                        "source_name": Path(filename.replace("\\", "/")).name,
                        "raw": frame.copy(deep=True),
                        "file_size": len(payload),
                        "sheets": sheets,
                        "active_sheet": active_sheet,
                        "status": {
                            "upload": "success", "eda": "pending", "preprocessing": "pending",
                            "validation": "pending", "apriori": "not_run", "kmeans": "not_run",
                            "bi": "pending", "recommendations": "pending",
                        },
                        "cache_key": cache_key,
                    })
                    st.success(
                        f"Dataset dimuat: {thousands(len(frame))} baris × "
                        f"{thousands(len(frame.columns))} kolom."
                    )
            except Exception as exc:
                LOGGER.exception("Unable to load uploaded dataset")
                st.error(f"Gagal memuat dataset: {exc}")
    if workspace.get("raw") is None:
        st.info("Muat dataset yang dipilih untuk melihat pratinjau dan memulai analisis.")
        return
    raw = workspace["raw"]
    st.markdown(f"**Dataset aktif:** `{workspace['source_name']}`")
    if workspace.get("active_sheet"):
        st.caption(f"Sheet aktif: {workspace['active_sheet']}")
    _metric_row([
        ("Baris", thousands(len(raw)), None),
        ("Kolom", thousands(len(raw.columns)), None),
        ("Duplikat identik", thousands(int(raw.duplicated().sum())), None),
        ("Ukuran file", f"{workspace.get('file_size', 0) / (1024 * 1024):.1f} MB", None),
    ])
    st.dataframe(raw.head(20), width="stretch", hide_index=True)
    if workspace.get("clean") is None and st.button("Proses EDA & cleaning", type="primary"):
        _run_analysis(workspace, cache_key, {
            "impute_missing": False,
            "numeric_strategy": "median",
            "categorical_strategy": "mode",
        })


def _require_analysis(workspace):
    if workspace.get("clean") is None:
        with st.container(border=True):
            st.markdown(
                '<p class="ri-page-eyebrow">ANALISIS BELUM TERSEDIA</p>'
                '<h2 class="ri-empty-title">Muat data untuk melanjutkan</h2>'
                '<p class="ri-empty-copy">Halaman ini membutuhkan dataset yang sudah '
                'dimuat dan diproses. Data sumber Anda tidak akan ditimpa.</p>',
                unsafe_allow_html=True,
            )
            if st.button(
                "Buka pengelolaan dataset",
                key=f"empty_dataset_{st.session_state.get('active_page', 'analysis')}",
                icon=":material/upload_file:",
                type="primary",
            ):
                st.session_state["active_page"] = "dataset"
                st.rerun()
        return False
    return True


def render_eda(workspace):
    if not _require_analysis(workspace):
        return
    raw = workspace["raw"]
    clean = workspace["clean"]
    profile = workspace["profiling"]
    missing_total = sum(column["missing"] for column in profile["column_profile"])
    _metric_row([
        ("Baris sumber", thousands(len(raw)), None),
        ("Kolom", thousands(len(raw.columns)), None),
        ("Missing values", thousands(missing_total), None),
        ("Duplikat identik", thousands(profile["duplicate_exact"]), None),
    ])
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.subheader("Missing values")
            _show_plot(missing_values_figure(profile), "Semua kolom pada sumber data sudah terisi.")
    with right:
        with st.container(border=True):
            st.subheader("Korelasi")
            _show_plot(correlation_figure(clean), "Diperlukan minimal dua kolom numerik.")
    st.subheader("Statistik deskriptif dan outlier")
    if workspace.get("numeric_summary"):
        st.dataframe(pd.DataFrame(workspace["numeric_summary"]), width="stretch", hide_index=True)
    else:
        st.info("Dataset tidak memiliki kolom numerik untuk diringkas.")
    st.subheader("Distribusi numerik")
    numeric_columns = list(clean.select_dtypes(include=np.number).columns)
    if numeric_columns:
        selected = st.selectbox("Pilih variabel", numeric_columns, key="eda_distribution_column")
        _show_plot(distribution_figure(clean, selected))
    else:
        st.info("Distribusi tidak tersedia karena tidak ada kolom numerik.")
    with st.expander("Profil setiap kolom"):
        st.dataframe(pd.DataFrame(profile["column_profile"]), width="stretch", hide_index=True)


def render_preprocessing(workspace, cache_key):
    if not _require_analysis(workspace):
        return
    current = workspace.get("analysis_options") or {
        "impute_missing": False, "numeric_strategy": "median", "categorical_strategy": "mode",
    }
    with st.form("preprocessing_options"):
        st.caption(
            "Strategi default bersifat konservatif. Imputasi opsional; sumber data tetap utuh."
        )
        impute = st.checkbox(
            "Imputasi missing values non-ID", value=bool(current.get("impute_missing", False)),
        )
        numeric_column, category_column = st.columns(2)
        with numeric_column:
            numeric_strategy = st.selectbox(
                "Strategi numerik", ["median", "mean"],
                index=["median", "mean"].index(current.get("numeric_strategy", "median")),
            )
        with category_column:
            st.selectbox("Strategi kategori", ["mode"], index=0, disabled=not impute)
        apply = st.form_submit_button("Terapkan preprocessing", type="primary")
    if apply:
        _run_analysis(workspace, cache_key, {
            "impute_missing": impute,
            "numeric_strategy": numeric_strategy,
            "categorical_strategy": "mode",
        })
    st.caption("Dataset sumber tidak ditimpa. Baris identik saja yang dihapus.")
    _metric_row([
        ("Baris sebelum", thousands(len(workspace["raw"])), None),
        ("Baris sesudah", thousands(len(workspace["clean"])), None),
        ("Baris dihapus", thousands(len(workspace["raw"]) - len(workspace["clean"])), None),
    ])
    left, right = st.columns(2)
    with left:
        _show_plot(rows_flow_figure(workspace.get("log")))
    with right:
        _show_plot(boxplot_figure(
            workspace["clean"],
            st.selectbox(
                "Kolom untuk boxplot",
                list(workspace["clean"].select_dtypes(include=np.number).columns),
                key="preprocessing_boxplot_column",
            ),
        ) if len(workspace["clean"].select_dtypes(include=np.number).columns) else None)
    raw_missing = workspace["raw"].isna().sum()
    clean_missing = workspace["clean"].isna().sum()
    missing_frame = pd.DataFrame({
        "Kolom": raw_missing.index,
        "Sebelum": raw_missing.values,
        "Sesudah": clean_missing.reindex(raw_missing.index).values,
    })
    st.subheader("Missing values · sebelum dan sesudah")
    st.dataframe(missing_frame, width="stretch", hide_index=True)
    st.subheader("Log preprocessing")
    st.dataframe(pd.DataFrame(workspace["log"]), width="stretch", hide_index=True)


def render_validation(workspace):
    if not _require_analysis(workspace):
        return
    left, right = st.columns(2)
    with left:
        _show_plot(missing_values_figure(workspace["profiling"]))
    with right:
        _show_plot(audit_severity_figure(workspace.get("validation_audit")))
    audit = pd.DataFrame(workspace.get("validation_audit") or [])
    st.subheader("Pemeriksaan aturan bisnis")
    if audit.empty:
        st.success("Tidak ada temuan audit.")
    else:
        st.dataframe(audit, width="stretch", hide_index=True)
    with st.expander("Riwayat preprocessing"):
        st.dataframe(pd.DataFrame(workspace.get("log") or []), width="stretch", hide_index=True)


def render_apriori(workspace):
    if not _require_analysis(workspace):
        return
    ready = workspace.get("apriori_ready")
    if not ready or not ready.get("ready"):
        with st.container(border=True):
            st.markdown(
                '<p class="ri-page-eyebrow">DATA BELUM MEMENUHI SYARAT</p>'
                '<h2 class="ri-empty-title">Apriori membutuhkan basket yang valid</h2>'
                '<p class="ri-empty-copy">Pastikan dataset memiliki sekurangnya dua '
                'transaksi dan dua produk setelah preprocessing.</p>',
                unsafe_allow_html=True,
            )
        return
    _metric_row([
        ("Transaksi", thousands(ready["transactions"]), None),
        ("Produk unik", thousands(ready["products"]), None),
        ("Baris basket", thousands(ready["rows"]), None),
        ("Item / basket", f"{ready['avg_items']:.2f}", None),
    ])
    st.caption(
        f"Support disarankan {ready['suggested_support']:.4f} · "
        f"{ready['support_note']}; confidence awal {ready['suggested_confidence']:.0%}."
    )
    with st.form("apriori_parameters"):
        support = st.number_input(
            "Minimum support", min_value=0.001, max_value=1.0,
            value=float(ready["suggested_support"]), step=0.001, format="%.4f",
        )
        confidence = st.number_input(
            "Minimum confidence", min_value=0.001, max_value=1.0,
            value=float(ready["suggested_confidence"]), step=0.05, format="%.3f",
        )
        run = st.form_submit_button("Jalankan Apriori", type="primary")
    if run:
        try:
            with st.spinner("Membentuk frequent itemsets dan association rules..."):
                result = run_apriori(workspace, float(support), float(confidence))
            st.success(f"{result['itemsets']} itemset dan {result['rules']} rules berhasil dihitung.")
        except Exception as exc:
            LOGGER.exception("Apriori failed")
            st.error(f"Apriori gagal: {exc}")
    if workspace.get("itemsets") is None:
        with st.container(border=True):
            st.markdown(
                '<p class="ri-page-eyebrow">ANALISIS SIAP DIJALANKAN</p>'
                '<h2 class="ri-empty-title">Belum ada pola yang dihitung</h2>'
                '<p class="ri-empty-copy">Sesuaikan support dan confidence bila perlu, '
                'lalu jalankan Apriori untuk melihat itemset dan rules dari transaksi aktual.</p>',
                unsafe_allow_html=True,
            )
        return
    meta = workspace.get("apriori_meta") or {}
    st.caption(
        f"Engine: {meta.get('engine', '—')} · Support terpakai: "
        f"{meta.get('min_support', 0):.4f} · Confidence: {meta.get('min_confidence', 0):.3f}"
    )
    for note in meta.get("notes", []):
        st.warning(note)
    left, right = st.columns(2)
    with left:
        _show_plot(itemsets_figure(workspace["itemsets"]))
    with right:
        _show_plot(rules_scatter_figure(workspace.get("rules")))
    st.subheader("Frequent itemsets")
    st.dataframe(_display_frame(workspace["itemsets"].head(100)), width="stretch", hide_index=True)
    st.subheader("Association rules")
    if workspace["rules"] is None or workspace["rules"].empty:
        st.info("Belum ada association rule pada ambang yang dipilih.")
    else:
        st.dataframe(_display_frame(workspace["rules"].head(100)), width="stretch", hide_index=True)
    _render_apriori_basket_prediction(workspace)


def _display_frame(frame):
    display = frame.copy()

    def format_value(value):
        if isinstance(value, (set, frozenset)):
            return " + ".join(sorted(map(str, value)))
        if isinstance(value, (list, tuple)):
            return " + ".join(map(str, value))
        return value

    for column in display.select_dtypes(include=["object"]).columns:
        display[column] = display[column].map(format_value)
    return display


def _render_apriori_basket_prediction(workspace):
    with st.expander("Rekomendasi produk untuk basket pilihan", expanded=False):
        rules = workspace.get("rules")
        if not isinstance(rules, pd.DataFrame) or rules.empty:
            st.info("Jalankan Apriori dengan ambang yang menghasilkan association rules terlebih dahulu.")
            return
        products = sorted({
            str(item)
            for column in ("antecedents", "consequents")
            for itemset in rules[column]
            for item in itemset
        })
        if not products:
            st.info("Tidak ada produk pada association rules untuk membuat rekomendasi.")
            return
        st.caption(
            "Pilih produk yang sudah ada di basket. Rekomendasi memakai association rules "
            "hasil Apriori; ini adalah asosiasi, bukan jaminan pembelian."
        )
        with st.form("apriori_basket_prediction_form"):
            basket = st.multiselect("Produk dalam basket", products, key="apriori_prediction_basket")
            limit = st.selectbox("Maksimum produk rekomendasi", [3, 5, 10, 20], index=1)
            submitted = st.form_submit_button("Rekomendasikan produk", type="primary")
        predictions = workspace.setdefault("predictions", {})
        if submitted:
            if not basket:
                st.warning("Pilih minimal satu produk dalam basket.")
            else:
                try:
                    result = recommend_from_basket(rules, basket, int(limit))
                    predictions["apriori_basket"] = {
                        "basket": sorted(basket),
                        "result": result,
                    }
                except Exception as exc:
                    LOGGER.exception("Apriori basket recommendation failed")
                    st.error(f"Gagal membuat rekomendasi basket: {exc}")
        result = predictions.get("apriori_basket")
        if result and result["basket"] == sorted(basket):
            recommendations = result["result"]
            if recommendations.empty:
                st.info("Tidak ada consequent yang cocok untuk kombinasi basket ini.")
            else:
                st.dataframe(recommendations, width="stretch", hide_index=True)


def render_segmentation(workspace):
    if not _require_analysis(workspace):
        return
    meta = workspace.get("kmeans_meta")
    if not meta:
        with st.container(border=True):
            st.markdown(
                '<p class="ri-page-eyebrow">SEGMENTASI BELUM DIJALANKAN</p>'
                '<h2 class="ri-empty-title">Bangun profil pelanggan berbasis RFM</h2>'
                '<p class="ri-empty-copy">K-Means akan membandingkan kandidat jumlah '
                'cluster dan menyajikan profil pelanggan dari data aktual.</p>',
                unsafe_allow_html=True,
            )
            run = st.button(
                "Jalankan K-Means",
                key="kmeans_run_initial",
                icon=":material/play_arrow:",
                type="primary",
            )
    else:
        run = st.button("Hitung ulang K-Means", key="kmeans_run_again")
    if run:
        try:
            with st.spinner("Menghitung fitur RFM, scaling, dan evaluasi kandidat cluster..."):
                result = run_kmeans(workspace)
            st.success(
                f"Segmentasi selesai: {thousands(result['customers'])} pelanggan, "
                f"{result['clusters']} cluster."
            )
        except Exception as exc:
            LOGGER.exception("K-Means failed")
            st.error(f"K-Means gagal: {exc}")
    meta = workspace.get("kmeans_meta")
    if not meta:
        return
    st.caption(
        f"k terpilih: {meta['chosen_k']} · tanggal referensi: {meta['reference_date']} · "
        f"fitur: {', '.join(meta['features'])}"
    )
    evaluation_col, segments_col = st.columns(2)
    with evaluation_col:
        st.subheader("Evaluasi model")
        _show_plot(kmeans_evaluation_figure(meta["candidate_scores"]))
    with segments_col:
        st.subheader("Peta pelanggan")
        _show_plot(cluster_scatter_figure(workspace.get("rfm")))
    with st.expander("Profil fitur", expanded=False):
        for feature in meta["features"]:
            _show_plot(cluster_boxplot_figure(workspace.get("rfm"), feature))
    st.subheader("Profil segmen")
    st.dataframe(workspace["cluster_profile"], width="stretch", hide_index=True)
    _render_kmeans_profile_prediction(workspace)


def _render_kmeans_profile_prediction(workspace):
    with st.expander("Prediksi segmen untuk profil pelanggan", expanded=False):
        artifact = workspace.get("kmeans_model")
        if not artifact:
            st.info("Hitung ulang K-Means untuk menyiapkan model prediksi segmen.")
            return
        features = artifact["features"]
        rfm = workspace.get("rfm")

        def default_value(feature, fallback):
            if isinstance(rfm, pd.DataFrame) and feature in rfm and not rfm[feature].dropna().empty:
                return max(0.0, float(rfm[feature].median()))
            return fallback

        st.caption(
            "Masukkan nilai RFM untuk menetapkan profil baru ke cluster yang sudah dibentuk. "
            f"Recency dihitung relatif ke {workspace['kmeans_meta']['reference_date']}. "
            "Ini bukan prediksi perpindahan segmen dari waktu ke waktu."
        )
        with st.form("kmeans_profile_prediction_form"):
            recency = 0.0
            if "Recency" in features:
                recency = st.number_input(
                    "Recency (hari sejak pembelian)",
                    min_value=0,
                    value=int(round(default_value("Recency", 0.0))),
                    step=1,
                )
            else:
                st.caption("Model ini tidak menggunakan tanggal/Recency.")
            frequency = st.number_input(
                "Frequency (jumlah transaksi)",
                min_value=0,
                value=int(round(default_value("Frequency", 1.0))),
                step=1,
            )
            monetary = st.number_input(
                "Monetary (total belanja)",
                min_value=0.0,
                value=default_value("Monetary", 0.0),
                step=1000.0,
            )
            submitted = st.form_submit_button("Prediksi cluster pelanggan", type="primary")
        predictions = workspace.setdefault("predictions", {})
        profile_input = {
            "recency": float(recency),
            "frequency": float(frequency),
            "monetary": float(monetary),
        }
        if submitted:
            try:
                cluster = predict_customer_segment(
                    artifact, recency, frequency, monetary,
                )
                predictions["kmeans_segment"] = {
                    "input": profile_input,
                    "cluster": cluster,
                }
            except Exception as exc:
                LOGGER.exception("K-Means customer segment prediction failed")
                st.error(f"Gagal memprediksi segmen: {exc}")
        result = predictions.get("kmeans_segment")
        if result and result["input"] == profile_input:
            st.metric("Cluster K-Means untuk profil ini", f"C{result['cluster']}")
            profile = workspace.get("cluster_profile")
            if isinstance(profile, pd.DataFrame) and "Cluster" in profile:
                segment = profile.loc[profile["Cluster"] == result["cluster"]]
                if not segment.empty:
                    st.caption("Ringkasan rata-rata segmen hasil K-Means:")
                    st.dataframe(segment, width="stretch", hide_index=True)


def _filtered_sales(frame, cols):
    total_col, qty_col, price_col = cols.get("total"), cols.get("quantity"), cols.get("price")
    if total_col:
        sales = pd.to_numeric(frame[total_col], errors="coerce")
        if qty_col:
            sales = sales.where(pd.to_numeric(frame[qty_col], errors="coerce") > 0)
        if price_col:
            sales = sales.where(pd.to_numeric(frame[price_col], errors="coerce") > 0)
        return sales
    if qty_col and price_col:
        return (
            pd.to_numeric(frame[qty_col], errors="coerce")
            * pd.to_numeric(frame[price_col], errors="coerce")
        )
    return None


def _render_bi_forecast(workspace, selected_regions):
    with st.expander("Forecast BI · prediksi bulanan hingga 12 bulan", expanded=False):
        frame = workspace["clean"]
        cols = workspace["columns"]
        date_col = cols.get("date")
        if not date_col or date_col not in frame:
            st.info("Forecast memerlukan kolom tanggal yang valid.")
            return

        targets = {}
        if cols.get("total") or (cols.get("quantity") and cols.get("price")):
            targets["Penjualan bersih"] = "Penjualan bersih"
        if cols.get("transaction"):
            targets["Jumlah transaksi"] = "Jumlah transaksi"
        if cols.get("quantity"):
            targets["Unit terjual"] = "Unit terjual"
        if not targets:
            st.info("Tidak ada target forecast yang cocok dengan kolom dataset.")
            return

        st.caption(
            "Forecast memakai seluruh histori tanggal tersedia dan wilayah yang dipilih; "
            "filter rentang tanggal pada visual BI tidak memotong histori model."
        )
        with st.form("bi_forecast_form"):
            target = st.selectbox("Apa yang ingin diprediksi?", list(targets))
            horizon = st.selectbox("Horizon forecast (bulan)", [1, 3, 6, 12], index=3)
            method = st.selectbox("Metode baseline", PREDICTION_METHODS)
            submitted = st.form_submit_button("Buat forecast", type="primary")
        key = {
            "target": target,
            "horizon": int(horizon),
            "method": method,
            "regions": sorted(selected_regions or []),
        }
        predictions = workspace.setdefault("predictions", {})
        if submitted:
            try:
                history = monthly_target_series(
                    frame,
                    cols,
                    targets[target],
                    regions=selected_regions,
                )
                forecast = forecast_monthly_series(history, horizon, method)
                predictions["bi_forecast"] = {
                    "key": key,
                    "history": history,
                    "forecast": forecast,
                }
            except Exception as exc:
                LOGGER.exception("BI forecast failed")
                st.error(f"Forecast gagal: {exc}")

        result = predictions.get("bi_forecast")
        if result and result["key"] == key:
            forecast = result["forecast"]
            total_forecast = float(forecast["forecast"].sum())
            total_value = (
                money(total_forecast)
                if target == "Penjualan bersih"
                else thousands(total_forecast)
            )
            st.metric(f"Total prediksi {target} · {horizon} bulan", total_value)
            _show_plot(forecast_figure(result["history"], forecast, target))
            st.dataframe(
                forecast.rename(columns={"month": "Bulan", "forecast": "Prediksi"}),
                width="stretch",
                hide_index=True,
            )
            st.caption(
                f"Baseline {method}, tanpa pemodelan musiman; hasil merupakan estimasi "
                "berdasarkan pola historis, bukan jaminan nilai aktual."
            )


def render_bi_dashboard(workspace):
    if not _require_analysis(workspace):
        return
    frame = workspace["clean"].copy()
    cols = workspace["columns"]
    date_col = cols.get("date")
    region_col = cols.get("region")
    selected_regions = []
    with st.container(border=True):
        st.caption("FILTERS")
        filter_columns = st.columns(2)
        if date_col and pd.api.types.is_datetime64_any_dtype(frame[date_col]):
            valid_dates = frame[date_col].dropna()
            if not valid_dates.empty:
                first, last = valid_dates.min().date(), valid_dates.max().date()
                selected_dates = filter_columns[0].date_input(
                    "Rentang tanggal", value=(first, last), min_value=first, max_value=last,
                    key="bi_date_filter",
                )
                if isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 2:
                    start, end = selected_dates
                    frame = frame.loc[
                        frame[date_col].between(
                            pd.Timestamp(start),
                            pd.Timestamp(end) + pd.Timedelta(days=1),
                            inclusive="left",
                        )
                    ]
        if region_col and region_col in frame:
            regions = sorted(frame[region_col].dropna().astype(str).unique())
            chosen = filter_columns[1].multiselect(
                "Wilayah",
                regions,
                default=[],
                placeholder="Semua wilayah",
                key="bi_region_filter_v2",
            )
            selected_regions = chosen
            if chosen:
                frame = frame.loc[frame[region_col].astype(str).isin(chosen)]
    sales = _filtered_sales(frame, cols)
    transaction_col, customer_col, product_col = (
        cols.get("transaction"), cols.get("customer"), cols.get("product")
    )
    net_sales = float(sales.sum(min_count=1) or 0) if sales is not None else None
    _metric_row([
        ("Penjualan bersih", money(net_sales), "Setelah filter yang dipilih"),
        ("Transaksi", thousands(frame[transaction_col].nunique()) if transaction_col else "—", None),
        ("Pelanggan", thousands(frame[customer_col].nunique()) if customer_col else "—", None),
        ("Unit terjual", thousands(pd.to_numeric(frame[cols["quantity"]], errors="coerce").sum())
         if cols.get("quantity") else "—", None),
    ])
    if frame.empty:
        st.info("Tidak ada transaksi yang cocok dengan filter tanggal atau wilayah.")
        _render_bi_forecast(workspace, selected_regions)
        return
    if sales is not None:
        frame["_dashboard_sales"] = sales
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.subheader("Tren penjualan")
            if date_col and sales is not None:
                monthly = frame.dropna(subset=[date_col]).assign(
                    _month=frame[date_col].dt.to_period("M").astype(str)
                ).groupby("_month", as_index=False)["_dashboard_sales"].sum()
                monthly.columns = ["month", "sales"]
                _show_plot(line_figure(monthly, "month", "sales", "Penjualan bulanan"))
            else:
                st.info("Trend memerlukan tanggal dan kolom penjualan.")
    with right:
        with st.container(border=True):
            st.subheader("Produk dengan penjualan tertinggi")
            if product_col and sales is not None:
                top = frame.groupby(product_col, dropna=True)["_dashboard_sales"].sum().nlargest(12)
                products = top.rename_axis("product").reset_index(name="sales")
                _show_plot(bar_figure(products, "product", "sales", "Penjualan per produk", horizontal=True))
            else:
                st.info("Kolom produk atau penjualan tidak tersedia.")
    if region_col and sales is not None:
        with st.container(border=True):
            st.subheader("Penjualan per wilayah")
            region_frame = (
                frame.groupby(region_col, dropna=True)["_dashboard_sales"]
                .sum().sort_values(ascending=False).head(20)
                .rename_axis("region").reset_index(name="sales")
            )
            _show_plot(bar_figure(region_frame, "region", "sales", "Penjualan per wilayah", horizontal=True))
    if workspace.get("cluster_profile") is not None:
        with st.container(border=True):
            st.subheader("Customer segmentation")
            _show_plot(bar_figure(
                workspace["cluster_profile"], "Cluster", "Customer_Count",
                "Jumlah pelanggan per cluster", color="Cluster",
            ))
    _render_bi_forecast(workspace, selected_regions)


def render_recommendations(workspace):
    if not _require_analysis(workspace):
        return
    recommendations = workspace.get("recommendations") or []
    if not recommendations:
        st.info("Jalankan analisis untuk menghasilkan rekomendasi berbasis data.")
        return
    priority = pd.DataFrame(recommendations).groupby("priority").size().rename("count").reset_index()
    left, right = st.columns([1, 2])
    with left:
        _show_plot(doughnut_figure(priority, "priority", "count", "Prioritas rekomendasi"))
    with right:
        for item in recommendations:
            with st.container(border=True):
                st.markdown(f"**{item['priority']} · {item['title']}**")
                st.write(item["evidence"])
                st.write(f"**Tindakan:** {item['action']}")
                st.caption(f"KPI: {item['kpi']} · Dasar: {item['basis']}")


def render_reports(workspace):
    if not _require_analysis(workspace):
        return
    results = workspace["results"]
    st.caption(
        f"Dataset: {workspace['source_name']} · "
        f"Dibuat: {results['generated_at']}"
    )
    _metric_row([
        ("Baris sumber", thousands(results.get("raw_rows", 0)), None),
        ("Kolom", thousands(results.get("raw_columns", 0)), None),
        ("Transaksi", thousands(results.get("transactions") or 0), None),
        ("Pelanggan", thousands(results.get("customers") or 0), None),
    ])
    left, right = st.columns(2)
    try:
        with left:
            with st.container(border=True):
                st.subheader("Workbook Excel")
                st.caption("Dataset, statistik, kualitas data, dan hasil algoritme.")
                with st.spinner("Menyusun workbook Excel..."):
                    excel = build_excel_report(workspace)
                st.download_button(
                    "Unduh laporan Excel", excel, "Retail_Intelligence_Report.xlsx",
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    icon=":material/table_view:",
                    width="stretch",
                )
        with right:
            with st.container(border=True):
                st.subheader("Laporan PDF")
                st.caption("Ringkasan eksekutif dengan metadata dan hasil analisis.")
                with st.spinner("Menyusun laporan PDF..."):
                    pdf = build_pdf_report(workspace)
                st.download_button(
                    "Unduh laporan PDF", pdf, "Retail_Intelligence_Report.pdf",
                    "application/pdf",
                    icon=":material/picture_as_pdf:",
                    width="stretch",
                )
    except Exception as exc:
        LOGGER.exception("Report generation failed")
        st.error(f"Gagal membuat laporan: {exc}")


def render_system(workspace=None):
    methodology, operations = st.columns(2)
    with methodology:
        with st.container(border=True):
            st.subheader("Metodologi")
            st.markdown(
                "- Profiling menghitung dimensi, tipe kolom, nilai kosong, duplikasi, "
                "statistik deskriptif, korelasi, dan pencilan.\n"
                "- Cleaning mempertahankan sumber unggahan. Imputasi bersifat opsional "
                "dan tidak diterapkan pada kolom identitas.\n"
                "- Apriori mencatat penyesuaian ambang support; K-Means mengevaluasi "
                "cluster RFM menggunakan silhouette.\n"
                "- Apriori memberi rekomendasi berbasis aturan asosiasi; K-Means "
                "menetapkan profil RFM baru ke cluster yang telah dilatih.\n"
                "- Forecast BI menggunakan baseline tren linear atau rata-rata bergerak "
                "non-musiman dan memerlukan sedikitnya tiga bulan histori.\n"
                "- EDA, preprocessing, dan validasi bersifat diagnostik; ketiganya tidak "
                "menghasilkan forecast sendiri."
            )
    with operations:
        with st.container(border=True):
            st.subheader("Batas operasional")
            st.markdown(
                "- Agregasi penjualan mengikuti kolom total yang terdeteksi. Verifikasi "
                "definisi diskon dan revenue sebelum pelaporan eksternal.\n"
                "- Session state dan cache TTL bersifat sementara, bukan penyimpanan permanen.\n"
                "- Akun demo publik bukan proteksi untuk data sensitif; gunakan kredensial "
                "privat dan identity provider produksi."
            )
    st.caption("Python · Streamlit · Pandas · Plotly · scikit-learn · ReportLab")


def render_developer(workspace=None):
    image = BASE_DIR / "static" / "img" / "deko.jpg"
    profile, project = st.columns([0.85, 1.65], gap="large")
    with profile:
        with st.container(border=True):
            if image.exists():
                st.image(str(image), width=190)
            st.markdown(
                '<p class="ri-profile-label">PROJECT DEVELOPER</p>'
                '<h2 class="ri-profile-name">Bernard M. Deny Akoit</h2>'
                '<p class="ri-profile-meta">NPM 51230129<br>'
                'Program Studi Teknologi Informasi</p>'
                '<div class="ri-profile-course">Business Intelligence · 2026</div>',
                unsafe_allow_html=True,
            )
    with project:
        with st.container(border=True):
            st.subheader("Tentang platform")
            st.write(
                "Retail Intelligence brings retail data preparation, quality review, "
                "market-basket discovery, customer segmentation, and business reporting "
                "into one evidence-led workspace."
            )
            st.subheader("Teknologi")
            st.caption(
                "Python · Streamlit · Pandas · Plotly · mlxtend · scikit-learn · "
                "openpyxl · ReportLab"
            )


PAGE_RENDERERS = {
    "overview": render_overview,
    "dataset": render_dataset,
    "eda": render_eda,
    "preprocessing": render_preprocessing,
    "validation": render_validation,
    "apriori": render_apriori,
    "segmentation": render_segmentation,
    "bi": render_bi_dashboard,
    "recommendations": render_recommendations,
    "reports": render_reports,
    "system": render_system,
    "pengembang": render_developer,
}


def render_page(page, workspace, username, cache_key):
    _render_page_header(page)
    if page == "overview":
        render_overview(workspace, username)
    elif page == "dataset":
        render_dataset(workspace, cache_key)
    elif page == "preprocessing":
        render_preprocessing(workspace, cache_key)
    else:
        PAGE_RENDERERS[page](workspace)
