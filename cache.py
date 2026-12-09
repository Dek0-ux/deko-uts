"""Short-lived, session-scoped caches for dataset analysis steps."""
import streamlit as st

from .preprocessing import preprocess
from .profiling import profile_data


@st.cache_data(show_spinner=False, ttl=1800, max_entries=64)
def cached_preprocess(session_key, frame, impute_missing, numeric_strategy, categorical_strategy):
    return preprocess(
        frame,
        impute_missing=impute_missing,
        numeric_strategy=numeric_strategy,
        categorical_strategy=categorical_strategy,
    )


@st.cache_data(show_spinner=False, ttl=1800, max_entries=64)
def cached_profile(session_key, frame):
    return profile_data(frame)
