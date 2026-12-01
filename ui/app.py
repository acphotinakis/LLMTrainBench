"""Financial experiment control panel."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from ui import evaluation_page, financial_dashboard, workflow

st.set_page_config(page_title="Financial model experiments", page_icon="📊", layout="wide")


def scratch():
    workflow.train(scratch=True)


pages = [
    st.Page(workflow.home, title="Home", icon="🏠", default=True),
    st.Page(workflow.data, title="Data", icon="📦"),
    st.Page(scratch, title="Train from scratch", icon="🧠"),
    st.Page(workflow.train, title="Fine-tune models", icon="🔧"),
    st.Page(evaluation_page.main, title="Evaluate", icon="📊", url_path="evaluate"),
    st.Page(financial_dashboard.main, title="Financial Results", icon="📈", url_path="results"),
]
st.navigation(pages).run()
