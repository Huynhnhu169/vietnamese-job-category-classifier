import os

os.environ["APP_MODE"] = "demo"

from streamlit.testing.v1 import AppTest


def test_streamlit_demo_has_only_user_facing_tabs():
    app = AppTest.from_file("streamlit_app.py", default_timeout=20).run()
    assert not app.exception
    labels = [tab.label for tab in app.tabs]
    assert labels == ["Phân loại công việc", "Việc làm tương tự", "Phân tích chuyên sâu"]
    assert "confidence" not in " ".join(item.value for item in app.markdown).casefold()
