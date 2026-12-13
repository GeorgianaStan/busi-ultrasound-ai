"""Teste end-to-end ale interfeței web cu Playwright (fluxul real al utilizatorului).

Rulare:  make serve   (într-un terminal)
         pytest -m e2e tests/e2e --base-url http://localhost:8000
"""
import re
from pathlib import Path

import pytest
from playwright.sync_api import Page, expect

from tests.conftest import png_bytes

pytestmark = pytest.mark.e2e


@pytest.fixture
def sample_image(tmp_path) -> Path:
    p = tmp_path / "ecografie_test.png"
    p.write_bytes(png_bytes(size=(300, 260), color=110))
    return p


def test_page_loads_with_active_model(page: Page, base_url):
    page.goto(base_url)
    expect(page).to_have_title(re.compile("BUSI AI"))
    expect(page.get_by_test_id("model-status")).to_contain_text("Model activ")
    expect(page.get_by_test_id("model-metrics")).to_contain_text("F1 macro")


def test_upload_shows_prediction_gradcam_and_history(page: Page, base_url, sample_image):
    page.goto(base_url)
    page.get_by_test_id("file-input").set_input_files(str(sample_image))

    result = page.get_by_test_id("result")
    expect(result).to_be_visible()
    expect(page.get_by_test_id("verdict")).to_have_text(re.compile("Normal|Benign|Malign"))
    expect(page.get_by_test_id("confidence")).to_have_text(re.compile(r"\d+\.\d%"))
    expect(page.get_by_test_id("gradcam")).to_have_attribute("src", re.compile("^data:image/png"))
    expect(page.get_by_test_id("history-row").first).to_contain_text("ecografie_test.png")


def test_doctor_feedback_is_saved(page: Page, base_url, sample_image):
    page.goto(base_url)
    page.get_by_test_id("file-input").set_input_files(str(sample_image))
    expect(page.get_by_test_id("result")).to_be_visible()
    page.get_by_test_id("feedback").get_by_role("button", name="Malign").click()
    expect(page.get_by_test_id("feedback-msg")).to_have_text("Feedback salvat: Malign")
    expect(page.get_by_test_id("history-row").first).to_contain_text("Malign")


def test_invalid_file_shows_error(page: Page, base_url, tmp_path):
    bad = tmp_path / "nu_e_imagine.png"
    bad.write_bytes(b"text oarecare")
    page.goto(base_url)
    page.get_by_test_id("file-input").set_input_files(str(bad))
    expect(page.get_by_test_id("error")).to_contain_text("nu este o imagine validă")
