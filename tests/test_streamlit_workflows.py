import os

os.environ["APP_MODE"] = "demo"

from streamlit.testing.v1 import AppTest


def test_streamlit_classification_search_and_insight_workflows():
    app = AppTest.from_file("streamlit_app.py", default_timeout=30).run()
    app.text_area(key="classification_text").set_value("Kỹ sư Python backend và SQL")
    app.button(key="classify_button").click().run()
    assert app.success and "Công nghệ thông tin" in app.success[0].value

    app.text_input(key="search_query").set_value("Python backend API")
    app.button(key="search_button").click().run()
    assert len(app.dataframe) == 1

    app.text_area(key="insight_text").set_value("Python backend API")
    app.button(key="insight_button").click().run()
    assert any("Nhóm nghề phù hợp nhất" in item.value for item in app.success)
    assert not app.exception
