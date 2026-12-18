"""Google Earth Engine initialization supporting Streamlit secrets and local CLI auth."""

import json
import ee
import streamlit as st


def init_earth_engine(project_id: str | None = None) -> tuple[bool, str]:
    """
    Initialize Google Earth Engine.
    Priority:
      1. st.secrets['gee_service_account'] (for Streamlit Cloud deployment)
      2. Local default credentials (~/.config/earthengine/credentials)
    Returns (success, status_message).
    """
    try:
        # Check if already initialized
        ee.Number(1).getInfo()
        return True, "Connected to Google Earth Engine."
    except Exception:
        pass

    # 1. Try Streamlit Secrets Service Account
    try:
        if "gee_service_account" in st.secrets:
            sa_info = dict(st.secrets["gee_service_account"])
            if "private_key" in sa_info:
                sa_info["private_key"] = sa_info["private_key"].replace("\\n", "\n")
            key_json = json.dumps(sa_info)
            credentials = ee.ServiceAccountCredentials(
                email=sa_info["client_email"],
                key_data=key_json,
            )
            proj = project_id or sa_info.get("project_id")
            ee.Initialize(credentials=credentials, project=proj)
            ee.Number(1).getInfo()
            return True, f"Connected via Service Account ({sa_info['client_email']})."
    except Exception as e:
        return False, f"Service Account auth failed: {e}"

    # 2. Try local credentials
    try:
        if project_id:
            ee.Initialize(project=project_id)
        else:
            ee.Initialize()
        ee.Number(1).getInfo()
        return True, "Connected via local Earth Engine credentials."
    except Exception as e:
        return False, (
            f"Earth Engine not authenticated ({e}). "
            "Configure `gee_service_account` in Streamlit Secrets or run `earthengine authenticate` locally, "
            "or switch to Offline Demo Mode in the sidebar."
        )