import os

os.environ["APP_MODE"] = "demo"

from streamlit.testing.v1 import AppTest


def test_streamlit_five_tab_smoke():
    app = AppTest.from_file("streamlit_app.py", default_timeout=20).run()
    assert not app.exception
    labels = [tab.label for tab in app.tabs]
    assert labels == ["Classification", "Similar Jobs", "Category Insights", "Model Evaluation", "Error Analysis"]
    assert "confidence" not in " ".join(item.value for item in app.markdown).casefold()
