from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def test_dashboard_runs_and_switches_mode():
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception
    at.selectbox[0].set_value("Metro").run()  # the map's mode
    assert not at.exception
    assert at.dataframe
