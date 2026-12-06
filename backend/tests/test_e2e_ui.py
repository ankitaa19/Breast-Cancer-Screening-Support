"""Frontend-to-backend integration: the number rendered in the browser must equal the API output.
Skipped automatically unless both servers are running (backend :8000, frontend :3000) and Playwright is installed."""
import json
import urllib.request

import pytest

pw = pytest.importorskip("playwright.sync_api")


def _get(url):
    return json.load(urllib.request.urlopen(url, timeout=3))


def _post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=10))


def _up(url):
    try:
        return _get(url).get("status") == "ok"
    except Exception:
        return False


@pytest.mark.skipif(not (_up("http://127.0.0.1:8000/api/health") and _up("http://127.0.0.1:3000/api/health")),
                    reason="start backend (8000) and frontend (3000) to run the UI integration test")
def test_ui_prediction_matches_backend():
    s = _get("http://127.0.0.1:8000/api/samples/410")
    api = _post("http://127.0.0.1:8000/api/predict", {"features": s["features"]})
    with pw.sync_playwright() as p:
        b = p.chromium.launch(); page = b.new_page()
        page.goto("http://127.0.0.1:3000/screening")
        page.wait_for_selector("option:has-text(\"#410\")", state="attached")
        page.select_option("select >> nth=0", label="#410 · Case C")
        page.click("text=Run prediction")
        page.wait_for_selector("text=Model malignancy score")
        shown = page.locator("text=Model malignancy score").locator("xpath=following-sibling::div[1]").inner_text()
        decision = page.locator("text=Flag for urgent pathologist review").count() > 0
        b.close()
    assert shown == f"{api['malignant_probability'] * 100:.1f}%"
    assert decision == api["flagged"]
