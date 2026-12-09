"""Verify landing, login, logout, and the authenticated Streamlit gate."""
import io
import os
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app
from modules.authentication import (
    PUBLIC_DEMO_PASSWORD,
    PUBLIC_DEMO_USERNAME,
    authenticate,
    auth_is_configured,
    load_auth_settings,
    make_password_hash,
)
from streamlit.testing.v1 import AppTest


username = "retail-analyst"
password = "a-private-test-password"
salt, password_hash = make_password_hash(password)
settings = {
    "username": username,
    "password_salt": salt,
    "password_hash": password_hash,
}
checks = {
    "navigation includes every module": len(app.NAV) == 12,
    "workspaces are independent": app.create_workspace() is not app.create_workspace(),
    "supported upload formats": (
        app.allowed("retail.xlsx")
        and app.allowed("retail.xls")
        and app.allowed("retail.csv")
        and not app.allowed("retail.json")
    ),
    "Indonesian number formatting": app.thousands(18513) == "18.513",
    "auth accepts correct credentials": authenticate(username, password, settings),
    "auth rejects incorrect credentials": not authenticate(username, "incorrect", settings),
    "auth rejects malformed configuration": not auth_is_configured({"username": username}),
}
csv_data, csv_sheets, csv_sheet = app.read_uploaded(
    io.BytesIO(b"Transaction_ID,Product_Name,Quantity\nT1,Tea,2\n"),
    "retail.csv",
)
checks["CSV upload parser reads transaction rows"] = (
    len(csv_data) == 1 and csv_sheets == [] and csv_sheet is None
    and csv_data.iloc[0]["Product_Name"] == "Tea"
)

with patch.dict(os.environ, {
    "APP_USERNAME": "",
    "APP_PASSWORD_SALT": "",
    "APP_PASSWORD_HASH": "",
}):
    demo_settings = load_auth_settings()
    checks["public demo credentials are valid defaults"] = (
        demo_settings.get("is_public_demo")
        and authenticate(PUBLIC_DEMO_USERNAME, PUBLIC_DEMO_PASSWORD, demo_settings)
    )

environment = {
    "APP_USERNAME": username,
    "APP_PASSWORD_SALT": salt,
    "APP_PASSWORD_HASH": password_hash,
}
with patch.dict(os.environ, environment):
    configured_settings = load_auth_settings()
    checks["private environment credentials override demo defaults"] = (
        not configured_settings.get("is_public_demo")
        and authenticate(username, password, configured_settings)
    )
    ui = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "streamlit_app.py"))
    ui.run(timeout=30)
    checks["first screen is cover, not dashboard"] = (
        not ui.exception and not ui.radio and any(
            button.label == "Login / Enter Platform" for button in ui.button
        )
    )
    next(button for button in ui.button if button.label == "Login / Enter Platform").click()
    ui.run(timeout=30)
    checks["login screen is shown"] = not ui.exception and len(ui.text_input) == 2
    ui.text_input[0].set_value(username)
    ui.text_input[1].set_value(password)
    next(button for button in ui.button if button.label == "Login").click()
    ui.run(timeout=30)
    checks["successful login unlocks modules"] = (
        not ui.exception and any(button.label == "Logout" for button in ui.button)
    )
    next(button for button in ui.button if button.label == "Dataset Management").click()
    ui.run(timeout=30)
    checks["grouped navigation opens dataset management"] = (
        not ui.exception and ui.session_state["active_page"] == "dataset"
        and any(option.label == "Pilih sumber dataset" for option in ui.radio)
    )
    next(button for button in ui.button if button.label == "Muat dataset P8").click()
    ui.run(timeout=30)
    checks["preloaded P8 workbook loads its raw data sheet"] = (
        not ui.exception
        and ui.session_state["workspace"]["source_name"] == "P8. UTS_Business Intelligence.xlsx"
        and ui.session_state["workspace"]["active_sheet"] == "Data_Raw"
        and len(ui.session_state["workspace"]["raw"]) > 0
    )
    ui.radio[0].set_value("Upload dataset baru")
    ui.run(timeout=30)
    checks["new dataset upload option is available"] = not ui.exception and bool(ui.file_uploader)
    logout_button = next(button for button in ui.button if button.label == "Logout")
    logout_button.click()
    ui.run(timeout=30)
    checks["logout returns to protected cover"] = not ui.exception and not ui.radio

with patch.dict(os.environ, {
    "APP_USERNAME": "",
    "APP_PASSWORD_SALT": "",
    "APP_PASSWORD_HASH": "",
}):
    demo_ui = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "streamlit_app.py"))
    demo_ui.run(timeout=30)
    next(button for button in demo_ui.button if button.label == "Login / Enter Platform").click()
    demo_ui.run(timeout=30)
    checks["demo login is prefilled and disclosed"] = (
        not demo_ui.exception
        and demo_ui.text_input[0].value == PUBLIC_DEMO_USERNAME
        and demo_ui.text_input[1].value == PUBLIC_DEMO_PASSWORD
        and any(PUBLIC_DEMO_PASSWORD in code.value for code in demo_ui.code)
    )
    next(button for button in demo_ui.button if button.label == "Login").click()
    demo_ui.run(timeout=30)
    checks["public demo login unlocks modules"] = (
        not demo_ui.exception and any(button.label == "Logout" for button in demo_ui.button)
    )

for name, passed in checks.items():
    print(f"[{'PASS' if passed else 'FAIL'}] {name}")
if not all(checks.values()):
    sys.exit(1)
print("ALL AUTHENTICATION AND COVER CHECKS PASSED")
