"""Face captura interfeței web (pentru README și prezentare).

Serverul trebuie să ruleze (make serve). Încarcă o ecografie malignă din setul de test.
    python scripts/capture_ui.py
"""
from pathlib import Path

import pandas as pd
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
URL = "http://localhost:8000"

index = pd.read_csv(ROOT / "data" / "index.csv")
image = index[(index.split == "test") & (index.label == "malignant")].iloc[0].path

(ROOT / "docs").mkdir(exist_ok=True)
with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    page.goto(URL)
    page.get_by_test_id("file-input").set_input_files(image)
    page.get_by_test_id("result").wait_for()
    page.wait_for_timeout(800)
    page.screenshot(path=str(ROOT / "docs" / "ui.png"), full_page=True)
    browser.close()
print("Salvat: docs/ui.png")
