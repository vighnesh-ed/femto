"""Main entrypoint and navigation controller for the FEMTO-ST RUL Dashboard.

Usage:
    streamlit run dashboard/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path
import streamlit as st

# Ensure repository root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 1. Page Configuration
st.set_page_config(
    page_title="FEMTO Bearing RUL Dashboard",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 2. Sidebar Branding & Project Context
with st.sidebar:
    st.markdown("## ⚙️ FEMTO-ST RUL")
    st.markdown("**Bearing Degradation & RUL Benchmark**")
    st.caption(
        "Interactive performance dashboard evaluating five deep-learning models on the "
        "FEMTO-ST / IEEE PHM 2012 Prognostics Challenge dataset."
    )
    st.markdown("---")
    st.markdown(
        "**Evaluated Models:**\n"
        "- **MLP** (Multilayer Perceptron)\n"
        "- **LSTM** (Long Short-Term Memory)\n"
        "- **GRU** (Gated Recurrent Unit)\n"
        "- **1D-CNN** (Temporal Convolution)\n"
        "- **CNN-LSTM** (Hybrid MC-Dropout)\n"
    )
    st.markdown("---")
    st.caption("Protocol: 6 Training Bearings | 11 Test Bearings | Seeds 0, 1, 2")


# 3. Multi-Page Navigation Setup
pages = {
    "Model Evaluation": [
        st.Page("pages/1_overview.py", title="Overview & Benchmark", icon="📊", default=True),
        st.Page("pages/2_curve_explorer.py", title="RUL Curve Explorer", icon="📈"),
        st.Page("pages/3_bearing_analysis.py", title="Bearing Analysis", icon="🔬"),
        st.Page("pages/4_error_diagnostics.py", title="Error Diagnostics", icon="🎯"),
        st.Page("pages/5_uncertainty_reliability.py", title="Uncertainty & Reliability", icon="🛡️"),
        st.Page("pages/6_computational_efficiency.py", title="Computational Efficiency", icon="⚡"),
    ],
    "Methodology & Audit": [
        st.Page("pages/7_reproducibility_methodology.py", title="Reproducibility & Methodology", icon="📋"),
    ],
}

nav = st.navigation(pages)
nav.run()

