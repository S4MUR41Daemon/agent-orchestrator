import os

import streamlit as st


def get(key: str) -> str:
    try:
        return st.secrets[key]
    except Exception:
        return os.getenv(key, "")
