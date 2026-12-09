"""Verify Streamlit deployment, secrets safety, and GitHub Pages cover config."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def check(name, condition):
    print(f"[{'PASS' if condition else 'FAIL'}] {name}")
    return condition


render = (ROOT / "render.yaml").read_text(encoding="utf-8")
requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
cover = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
workflow = (ROOT / ".github" / "workflows" / "pages.yml").read_text(encoding="utf-8")
application = (ROOT / "streamlit_app.py").read_text(encoding="utf-8")
gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
config = (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")

checks = [
    check("Render starts the Streamlit entry point", "streamlit run streamlit_app.py" in render),
    check("Render can start with the documented public demo account",
          "APP_USERNAME" not in render and "APP_PASSWORD_HASH" not in render),
    check("Streamlit and Plotly dependencies are declared",
          "streamlit>=" in requirements and "plotly>=" in requirements),
    check("Flask, Gunicorn, and Matplotlib are removed",
          all(package not in requirements for package in ("flask", "gunicorn", "matplotlib"))),
    check("All modules are behind the login gate", "if not st.session_state[\"authenticated\"]" in application),
    check("Secrets file is ignored by Git", ".streamlit/secrets.toml" in gitignore),
    check("Streamlit upload size matches app limit", "maxUploadSize = 100" in config),
    check("Pages cover remains static", "<title>Retail Intelligence" in cover and "{{" not in cover),
    check("Pages cover links to configurable app URL", "RETAIL_APP_URL" in cover),
    check("Pages workflow packages the static cover", "cp docs/index.html docs/config.js site/" in workflow),
]

if not all(checks):
    sys.exit(1)
print("ALL DEPLOYMENT CHECKS PASSED")
