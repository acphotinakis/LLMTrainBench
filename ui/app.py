"""Financial experiment control panel."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from ui import experiment_page, financial_dashboard

st.set_page_config(page_title="Financial model experiments", page_icon="📊", layout="wide")


def scratch():
    experiment_page.train(scratch=True)


pages = [
    st.Page(experiment_page.home, title="Home", icon="🏠", default=True),
    st.Page(experiment_page.data, title="Data", icon="📦"),
    st.Page(scratch, title="Train from scratch", icon="🧠"),
    st.Page(experiment_page.train, title="Fine-tune models", icon="🔧"),
    st.Page(experiment_page.evaluate, title="Evaluate", icon="📊", url_path="evaluate"),
    st.Page(financial_dashboard.main, title="Financial Results", icon="📈", url_path="results"),
]
st.navigation(pages).run()
