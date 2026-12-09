"""End-to-end smoke test for the Streamlit app's analysis and exports."""
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from test_support import analyzed_workspace
import app as appmod

w = analyzed_workspace()
checks = {
    "sample dataset rows": len(w["raw"]) == 18513,
    "initial analysis": w["results"] is not None,
    "readiness and audit": bool(w["apriori_ready"]) and bool(w["validation_audit"]),
}
apriori = appmod.run_apriori(w, min_support=w["apriori_ready"]["suggested_support"], min_confidence=0.3)
checks["Apriori output"] = apriori["itemsets"] > 0 and apriori["rules"] > 0
kmeans = appmod.run_kmeans(w)
checks["K-Means output"] = kmeans["clusters"] >= 2 and kmeans["customers"] > 0
excel = appmod.build_excel_report(w)
checks["Excel report"] = len(pd.ExcelFile(io.BytesIO(excel)).sheet_names) >= 5
pdf = appmod.build_pdf_report(w)
checks["PDF report"] = pdf.startswith(b"%PDF")

for name, passed in checks.items():
    print(f"[{'PASS' if passed else 'FAIL'}] {name}")
if not all(checks.values()):
    sys.exit(1)
print("ALL STREAMLIT SMOKE CHECKS PASSED")
