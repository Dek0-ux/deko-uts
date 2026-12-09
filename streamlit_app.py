
"""Premium Retail Intelligence Streamlit entry point."""
from __future__ import annotations

import logging
import secrets

import streamlit as st

from authentication import authenticate, auth_is_configured, load_auth_settings
from common import BASE_DIR, NAV, NAV_GROUPS, create_workspace
from ui import render_page


LOGGER = logging.getLogger("retail_intelligence")

# AKUN YANG DITAMPILKAN PADA CARD LOGIN
PUBLIC_USERNAME = "admin"
PUBLIC_PASSWORD = "NusaMart#BI2026!Awan"

NAV_ICONS = {
    "overview": ":material/dashboard:",
    "dataset": ":material/database:",
    "eda": ":material/query_stats:",
    "preprocessing": ":material/tune:",
    "validation": ":material/fact_check:",
    "apriori": ":material/shopping_basket:",
    "segmentation": ":material/groups:",
    "bi": ":material/monitoring:",
    "recommendations": ":material/lightbulb:",
    "reports": ":material/file_download:",
    "system": ":material/settings:",
    "pengembang": ":material/person:",
}


def _apply_theme():
    css_path = BASE_DIR / "premium.css"

    if not css_path.is_file():
        st.error(
            "File premium.css tidak ditemukan. "
            "Pastikan file berada sejajar dengan streamlit_app.py."
        )
        st.stop()

    css = css_path.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def _render_cover():
    left, right = st.columns([1.55, 0.8], gap="large")

    with left:
        st.markdown(
            '<div class="ri-cover-brand"><span class="ri-brand-mark">✦</span>'
            '<span class="ri-cover-brand-name">RETAIL<br>INTELLIGENCE</span></div>'
            '<section class="ri-cover-hero">'
            '<p class="ri-hero-kicker">BUSINESS INTELLIGENCE · DATA MINING</p>'
            '<h1 class="ri-hero-title">Turn Data Into <span>Decisions.</span></h1>'
            '<p class="ri-hero-copy">Satu ruang kerja untuk memahami transaksi, '
            'menemukan pola belanja, dan mengubah analisis ritel menjadi keputusan '
            'yang dapat ditindaklanjuti.</p></section>',
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="ri-feature-list">'
            '<div class="ri-feature"><span class="ri-feature-label">01 · UNDERSTAND</span>'
            '<span class="ri-feature-copy">Kualitas dan perilaku data.</span></div>'
            '<div class="ri-feature"><span class="ri-feature-label">02 · DISCOVER</span>'
            '<span class="ri-feature-copy">Pola produk dan segmen pelanggan.</span></div>'
            '<div class="ri-feature"><span class="ri-feature-label">03 · DECIDE</span>'
            '<span class="ri-feature-copy">Insight, rekomendasi, dan laporan.</span></div>'
            '</div>',
            unsafe_allow_html=True,
        )

        st.caption(
            "MATA KULIAH · Business Intelligence / "
            "PROGRAM · Teknologi Informasi"
        )

        if st.button(
            "Login / Enter Platform",
            type="primary",
            width="stretch",
        ):
            st.session_state["show_login"] = True
            st.rerun()

    with right:
        with st.container(border=True):
            image = BASE_DIR / "static" / "img" / "deko.jpg"

            if image.is_file():
                st.image(str(image), width=180)

            st.markdown(
                '<p class="ri-profile-label">DEVELOPER</p>'
                '<h2 class="ri-profile-name">Bernard M. Deny Akoit</h2>'
                '<p class="ri-profile-meta">NPM 51230129<br>'
                'Program Studi Teknologi Informasi</p>'
                '<div class="ri-profile-course">Business Intelligence · 2026</div>',
                unsafe_allow_html=True,
            )

    st.markdown(
        '<div class="ri-footer">© 2026 Retail Intelligence · '
        'Built for evidence-led retail decisions</div>',
        unsafe_allow_html=True,
    )


def _render_login(settings):
    with st.container(key="ri_login_panel"):

        st.markdown(
            '<div class="ri-eyebrow">WORKSPACE ACCESS</div>'
            '<h1 class="ri-login-heading">Masuk ke platform</h1>'
            '<p class="ri-login-copy">Lanjutkan ke ruang kerja analitik '
            'Retail Intelligence.</p>',
            unsafe_allow_html=True,
        )

        # CARD INFORMASI AKUN LOGIN
        with st.container(border=True):
            st.markdown("### 🔐 AKUN AKSES NUSAMART")

            st.caption(
                "Gunakan informasi akun berikut untuk mengakses "
                "platform Retail Intelligence."
            )

            st.markdown("**USERNAME**")
            st.code(PUBLIC_USERNAME, language=None)

            st.markdown("**PASSWORD**")
            st.code(PUBLIC_PASSWORD, language=None)

            st.caption(
                "Silakan gunakan akun di atas untuk masuk ke sistem."
            )

        # PEMERIKSAAN KONFIGURASI AUTENTIKASI
        configured = auth_is_configured(settings)

        if not configured:
            st.error(
                "Konfigurasi autentikasi tidak lengkap atau tidak valid."
            )
            st.info(
                "Periksa username, salt, dan hash password pada "
                "Secrets Streamlit Cloud."
            )

        # FORM LOGIN
        with st.form("login_form", clear_on_submit=True):

            username = st.text_input(
                "Username",
                max_chars=128,
                autocomplete="username",
            )

            password = st.text_input(
                "Password",
                type="password",
                max_chars=1024,
                autocomplete="current-password",
            )

            submit = st.form_submit_button(
                "Login",
                type="primary",
                disabled=not configured,
                width="stretch",
            )

        if submit:

            if not username.strip() or not password:
                st.error("Username dan password wajib diisi.")
                return

            if authenticate(username, password, settings):

                st.session_state["authenticated"] = True
                st.session_state["username"] = settings["username"]
                st.session_state["show_login"] = False
                st.session_state["active_page"] = "overview"
                st.session_state["login_failures"] = 0

                st.rerun()

            st.session_state["login_failures"] = (
                st.session_state.get("login_failures", 0) + 1
            )

            LOGGER.warning("Rejected login attempt")

            st.error("Username atau password tidak valid.")

        if st.button(
            "Kembali ke cover",
            type="secondary",
        ):
            st.session_state["show_login"] = False
            st.rerun()

        failures = st.session_state.get("login_failures", 0)

        if failures >= 5:
            st.warning(
                "Terlalu banyak percobaan login pada sesi ini. "
                "Muat ulang aplikasi atau hubungi administrator."
            )


def _logout():
    st.session_state["authenticated"] = False
    st.session_state.pop("username", None)
    st.session_state["show_login"] = False
    st.session_state["workspace"] = create_workspace()
    st.session_state["clear_user_inputs"] = True
    st.session_state["cache_key"] = secrets.token_urlsafe(24)

    st.rerun()


def main():

    st.set_page_config(
        page_title="Retail Intelligence",
        page_icon="✦",
        layout="wide",
        initial_sidebar_state="auto",
    )

    _apply_theme()

    if st.session_state.pop("clear_user_inputs", False):
        for key in ("active_page", "dataset_upload", "dataset_sheet"):
            st.session_state.pop(key, None)

    st.session_state.setdefault("authenticated", False)
    st.session_state.setdefault("show_login", False)
    st.session_state.setdefault("active_page", "overview")

    if "workspace" not in st.session_state:
        st.session_state["workspace"] = create_workspace()

    st.session_state.setdefault(
        "cache_key",
        secrets.token_urlsafe(24),
    )

    settings = load_auth_settings()

    # HALAMAN SEBELUM LOGIN
    if not st.session_state["authenticated"]:

        if st.session_state["show_login"]:
            _render_login(settings)
        else:
            _render_cover()

        return

    # WORKSPACE SETELAH LOGIN
    workspace = st.session_state["workspace"]
    workspace["cache_key"] = st.session_state["cache_key"]

    page_labels = {
        key: label
        for key, label, _, _ in NAV
    }

    if st.session_state.get("active_page") not in page_labels:
        st.session_state["active_page"] = "overview"

    active_page = st.session_state["active_page"]

    # SIDEBAR
    st.sidebar.markdown(
        '<div class="ri-brand"><span class="ri-brand-mark">✦</span>'
        "<span>RETAIL<br>INTELLIGENCE</span></div>",
        unsafe_allow_html=True,
    )

    with st.sidebar.container(border=True):

        st.caption("SIGNED IN AS")
        st.markdown(f"**{st.session_state['username']}**")

        st.caption("ACTIVE DATASET")
        st.caption(
            workspace.get("source_name") or "No dataset loaded"
        )

    # NAVIGASI
    for group, page_keys in NAV_GROUPS:

        with st.sidebar.expander(
            group,
            expanded=active_page in page_keys,
        ):

            for key in page_keys:

                _, label, _, _ = next(
                    item for item in NAV if item[0] == key
                )

                if st.button(
                    label,
                    key=f"navigation_{key}",
                    icon=NAV_ICONS[key],
                    type=(
                        "primary"
                        if active_page == key
                        else "secondary"
                    ),
                    width="stretch",
                ):

                    st.session_state["active_page"] = key
                    st.rerun()

    st.sidebar.divider()

    # RESET WORKSPACE
    if st.sidebar.button(
        "Reset workspace",
        width="stretch",
    ):

        st.session_state["cache_key"] = secrets.token_urlsafe(24)

        st.session_state["workspace"] = create_workspace()

        st.session_state["workspace"]["cache_key"] = (
            st.session_state["cache_key"]
        )

        st.session_state.pop("dataset_upload", None)
        st.session_state.pop("dataset_sheet", None)

        st.rerun()

    # LOGOUT
    if st.sidebar.button(
        "Logout",
        width="stretch",
    ):
        _logout()

    # RENDER HALAMAN UTAMA
    render_page(
        active_page,
        workspace,
        st.session_state["username"],
        st.session_state["cache_key"],
    )


if __name__ == "__main__":
    main()
