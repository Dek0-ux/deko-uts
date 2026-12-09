from __future__ import annotations

import io

import pandas as pd

from .common import money
from .dashboard import calculate_analysis

def build_excel_report(w):
    if w.get("raw") is None:
        raise ValueError("Belum ada dataset.")
    if w.get("clean") is None:
        calculate_analysis(w)
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        summary = [
            {"Metrik": "Sumber", "Nilai": w["source_name"]},
            {"Metrik": "Waktu analisis", "Nilai": w["results"].get("generated_at")},
            {"Metrik": "Baris mentah", "Nilai": len(w["raw"])},
            {"Metrik": "Baris bersih", "Nilai": len(w["clean"])},
        ]
        pd.DataFrame(summary).to_excel(writer, index=False, sheet_name="Executive_Summary")
        pd.DataFrame(w["profiling"]["column_profile"]).to_excel(
            writer, index=False, sheet_name="Data_Profiling"
        )
        pd.DataFrame(w["quality"]["column_profile"]).to_excel(
            writer, index=False, sheet_name="Data_Quality"
        )
        pd.DataFrame(w["log"]).to_excel(writer, index=False, sheet_name="Preprocessing_Log")
        w["clean"].to_excel(writer, index=False, sheet_name="Data_Clean")
        if w.get("itemsets") is not None and not w["itemsets"].empty:
            itemsets = w["itemsets"].copy()
            if "itemsets" in itemsets:
                itemsets["itemsets"] = itemsets["itemsets"].map(
                    lambda value: ", ".join(map(str, value))
                    if isinstance(value, frozenset) else str(value)
                )
            itemsets.to_excel(writer, index=False, sheet_name="Frequent_Itemsets")
        if w.get("rules") is not None and not w["rules"].empty:
            rules = w["rules"].copy()
            for column in ("antecedents", "consequents"):
                if column in rules:
                    rules[column] = rules[column].map(
                        lambda value: ", ".join(map(str, value))
                        if isinstance(value, frozenset) else str(value)
                    )
            rules.to_excel(writer, index=False, sheet_name="Association_Rules")
        if w.get("rfm") is not None:
            w["rfm"].to_excel(writer, index=False, sheet_name="RFM_Analysis")
        if w.get("cluster_profile") is not None:
            w["cluster_profile"].to_excel(writer, index=False, sheet_name="Cluster_Profile")
        if w.get("recommendations"):
            pd.DataFrame(w["recommendations"]).to_excel(
                writer, index=False, sheet_name="Recommendations"
            )
        if w.get("kmeans_meta"):
            pd.DataFrame(w["kmeans_meta"]["candidate_scores"]).to_excel(
                writer, index=False, sheet_name="KMeans_Evaluation"
            )
        from openpyxl.styles import Font, PatternFill

        for worksheet in writer.book.worksheets:
            worksheet.freeze_panes = "A2"
            worksheet.auto_filter.ref = worksheet.dimensions
            for cell in worksheet[1]:
                cell.fill = PatternFill("solid", fgColor="172554")
                cell.font = Font(color="FFFFFF", bold=True)
            for cells in worksheet.columns:
                letter = cells[0].column_letter
                width = min(42, max(12, max(len(str(cell.value or "")) for cell in cells[:200]) + 2))
                worksheet.column_dimensions[letter].width = width
    return buffer.getvalue()

def build_pdf_report(w):
    if w.get("raw") is None:
        raise ValueError("Belum ada dataset.")
    if w.get("clean") is None:
        calculate_analysis(w)
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
    )
    from xml.sax.saxutils import escape

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4, rightMargin=1.6 * cm, leftMargin=1.6 * cm,
        topMargin=1.6 * cm, bottomMargin=1.6 * cm,
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="NavyTitle", parent=styles["Title"], textColor=colors.HexColor("#172554"),
        fontSize=24, leading=28,
    ))
    result = w["results"]
    story = [
        Paragraph("RETAIL INTELLIGENCE", styles["NavyTitle"]),
        Paragraph("Business Intelligence &amp; Data Mining Report", styles["Heading2"]),
        Spacer(1, 0.5 * cm),
        Paragraph(f"Sumber dataset: {escape(str(w['source_name']))}", styles["BodyText"]),
        Paragraph(f"Waktu analisis: {result.get('generated_at')}", styles["BodyText"]),
        Spacer(1, 0.4 * cm),
        Paragraph("Ringkasan Eksekutif", styles["Heading1"]),
    ]
    rows = [
        ["Metrik", "Hasil"],
        ["Baris data mentah", str(result["raw_rows"])],
        ["Baris data bersih", str(result["clean_rows"])],
        ["Kolom", str(result["clean_columns"])],
        ["Transaksi unik", str(result.get("transactions") or "Tidak tersedia")],
        ["Pelanggan unik", str(result.get("customers") or "Tidak tersedia")],
        ["Penjualan sementara tervalidasi", money(result.get("net_sales"))],
    ]
    summary = Table(rows, colWidths=[8 * cm, 8 * cm], repeatRows=1)
    summary.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#172554")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("PADDING", (0, 0), (-1, -1), 7),
    ]))
    story.extend([summary, Spacer(1, 0.5 * cm), Paragraph("Log Preprocessing", styles["Heading1"])])
    log_rows = [["Tahap", "Tindakan"]] + [
        [escape(str(row["step"])), escape(str(row["action"])[:180])] for row in w["log"]
    ]
    log_table = Table(log_rows, colWidths=[5 * cm, 11 * cm], repeatRows=1)
    log_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0E7490")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.extend([log_table, Spacer(1, 0.4 * cm)])
    if w.get("rules") is not None and not w["rules"].empty:
        story.append(Paragraph("Association Rules (Top 10)", styles["Heading1"]))
        rule_rows = [["Antecedent", "Consequent", "Support", "Confidence", "Lift"]]
        for _, row in w["rules"].head(10).iterrows():
            rule_rows.append([
                escape(str(row.get("antecedents_text", ""))[:45]),
                escape(str(row.get("consequents_text", ""))[:45]),
                f"{row.get('support', 0):.3f}", f"{row.get('confidence', 0):.3f}",
                f"{row.get('lift', 0):.3f}",
            ])
        rule_table = Table(
            rule_rows, colWidths=[4 * cm, 4 * cm, 2 * cm, 2.5 * cm, 2 * cm], repeatRows=1
        )
        rule_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#172554")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#CBD5E1")),
            ("FONTSIZE", (0, 0), (-1, -1), 7),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(rule_table)
    if w.get("cluster_profile") is not None and not w["cluster_profile"].empty:
        story.extend([Spacer(1, 0.4 * cm), Paragraph("Profil Cluster K-Means", styles["Heading1"])])
        clusters = w["cluster_profile"].round(2)
        story.append(Table(
            [list(clusters.columns)] + clusters.values.tolist(), repeatRows=1,
            style=TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F766E")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#CBD5E1")),
                ("FONTSIZE", (0, 0), (-1, -1), 7),
            ]),
        ))
    story.extend([
        Spacer(1, 0.5 * cm),
        Paragraph("Catatan Metodologi &amp; Keterbatasan", styles["Heading1"]),
        Paragraph(
            "Laporan ini dibuat dari dataset yang diunggah pada sesi aktif. Nilai penjualan "
            "bersih merupakan agregasi sementara setelah filter validitas numerik yang tersedia; "
            "hasil harus ditafsirkan bersama log preprocessing. Outlier tidak otomatis dihapus. "
            "Hasil Apriori dan K-Means hanya ditampilkan jika algoritma berhasil dijalankan.",
            styles["BodyText"],
        ),
    ])
    doc.build(story)
    return buffer.getvalue()
