"""Credential loading and PBKDF2 verification for the Streamlit login gate."""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError


PASSWORD_ITERATIONS = 600_000
PUBLIC_DEMO_USERNAME = "demo"
PUBLIC_DEMO_PASSWORD = "retail2026"
PUBLIC_DEMO_PASSWORD_SALT = "9c4a8f751b6d02e3a8c1475f0d92bb61"
PUBLIC_DEMO_PASSWORD_HASH = "80219561d2041c5f73bc17570f9688086f3fe5ccf63bd44a547d4eec3456b47f"


def load_auth_settings():
    settings = {}
    try:
        settings.update(dict(st.secrets.get("auth", {})))
    except StreamlitSecretNotFoundError:
        pass
    for key, environment_key in (
        ("username", "APP_USERNAME"),
        ("password_hash", "APP_PASSWORD_HASH"),
        ("password_salt", "APP_PASSWORD_SALT"),
    ):
        if os.environ.get(environment_key):
            settings[key] = os.environ[environment_key]
    credential_keys = ("username", "password_hash", "password_salt")
    if not any(settings.get(key) for key in credential_keys):
        return {
            "username": PUBLIC_DEMO_USERNAME,
            "password": PUBLIC_DEMO_PASSWORD,
            "password_hash": PUBLIC_DEMO_PASSWORD_HASH,
            "password_salt": PUBLIC_DEMO_PASSWORD_SALT,
            "is_public_demo": True,
        }
    settings["is_public_demo"] = False
    return settings


def auth_is_configured(settings):
    if not all(settings.get(key) for key in ("username", "password_hash", "password_salt")):
        return False
    try:
        return len(bytes.fromhex(settings["password_hash"])) == hashlib.sha256().digest_size and bool(
            bytes.fromhex(settings["password_salt"])
        )
    except ValueError:
        return False


def make_password_hash(password, salt=None):
    if not isinstance(password, str) or not password:
        raise ValueError("Password tidak boleh kosong.")
    salt_bytes = bytes.fromhex(salt) if salt else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt_bytes, PASSWORD_ITERATIONS
    )
    return salt_bytes.hex(), digest.hex()


def verify_password(password, settings):
    if not auth_is_configured(settings) or not isinstance(password, str):
        return False
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(settings["password_salt"]),
        PASSWORD_ITERATIONS,
    )
    return hmac.compare_digest(digest.hex(), settings["password_hash"].lower())


def authenticate(username, password, settings):
    if not auth_is_configured(settings) or not isinstance(username, str):
        return False
    username_matches = hmac.compare_digest(
        username.strip().encode("utf-8"),
        settings["username"].strip().encode("utf-8"),
    )
    password_matches = verify_password(password, settings)
    return username_matches and password_matches
