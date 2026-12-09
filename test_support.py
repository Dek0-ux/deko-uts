"""Shared fixture helpers for the standalone test scripts."""
import io
from pathlib import Path

import app


ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "P8. UTS_Business Intelligence.xlsx"


def analyzed_workspace():
    workspace = app.create_workspace()
    with DATASET.open("rb") as source:
        raw, sheets, active_sheet = app.read_uploaded(io.BytesIO(source.read()), DATASET.name)
    workspace.update({
        "source_name": DATASET.name,
        "raw": raw,
        "sheets": sheets,
        "active_sheet": active_sheet,
    })
    app.calculate_analysis(workspace)
    return workspace
