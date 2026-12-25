"""
Capture genuine, crisp, uncropped screenshots of the running Streamlit app
using Playwright and verify zero errors/tracebacks across every page.
"""
from pathlib import Path
import time
import urllib.request
from playwright.sync_api import sync_playwright

BASE_URL = "http://127.0.0.1:8501"
OUT_DIR = Path(__file__).resolve().parent / "screenshots"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def wait_for_server(url: str, timeout: float = 30.0) -> None:
    start = time.time()
    while time.time() - start < timeout:
        try:
            with urllib.request.urlopen(url + "/_stcore/health", timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.6)
    raise RuntimeError("Streamlit server did not become ready in time.")


def wait_idle(page, extra_ms: int = 1200) -> None:
    page.wait_for_timeout(800)
    try:
        page.wait_for_selector('[data-testid="stStatusWidget"]', state="hidden", timeout=12000)
    except Exception:
        pass
    page.wait_for_timeout(extra_ms)


def assert_no_errors(page, label: str) -> None:
    err_count = page.locator('[data-testid="stException"]').count()
    body_text = page.inner_text("body")
    if err_count > 0 or "Traceback (most recent call last)" in body_text:
        raise AssertionError(f"Streamlit exception detected on {label}!")
    print(f"[OK] {label} rendered cleanly (0 exceptions)")


def scroll_main_to(page, y: int) -> None:
    page.evaluate(
        """(pos) => {
            const scrollers = document.querySelectorAll('[data-testid="stMain"], section.main, [data-testid="stAppViewContainer"]');
            scrollers.forEach(el => { el.scrollTop = pos; });
            window.scrollTo(0, pos);
        }""",
        y,
    )
    page.wait_for_timeout(450)


def click_nav(page, label_contains: str) -> None:
    page.locator('[data-testid="stSidebar"] label', has_text=label_contains).first.click()
    wait_idle(page, 1400)
    scroll_main_to(page, 0)


def main() -> None:
    wait_for_server(BASE_URL)
    print("Streamlit server is healthy at", BASE_URL)

    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path="/usr/bin/google-chrome",
            headless=True,
            args=["--no-sandbox", "--disable-dev-shm-usage"],
        )
        context = browser.new_context(
            viewport={"width": 1440, "height": 1080},
            device_scale_factor=2,
        )
        page = context.new_page()

        # 1. Home page
        page.goto(BASE_URL, wait_until="domcontentloaded", timeout=30000)
        page.wait_for_selector(".hero-card", timeout=20000)
        wait_idle(page, 1500)
        assert_no_errors(page, "Home")
        page.screenshot(path=str(OUT_DIR / "01_home.png"), full_page=False)

        # 2. Predict Performance form (initial Average Student)
        click_nav(page, "Predict Performance")
        page.wait_for_selector("button:has-text('Predict Performance')", timeout=15000)
        assert_no_errors(page, "Predict Form")
        page.screenshot(path=str(OUT_DIR / "02_predict_form.png"), full_page=False)

        # 3. High Achiever preset + Predict Performance
        page.locator("button", has_text="High Achiever").first.click()
        wait_idle(page, 900)
        page.locator("button", has_text="Predict Performance").first.click()
        page.wait_for_selector(".result-banner", timeout=20000)
        wait_idle(page, 1500)
        assert_no_errors(page, "Predict Result (High Achiever)")
        scroll_main_to(page, 560)
        page.screenshot(path=str(OUT_DIR / "03_result_high.png"), full_page=False)

        # 4. Needs Support preset + Predict Performance (What-If + Improvement tips)
        scroll_main_to(page, 0)
        page.locator("button", has_text="Needs Support").first.click()
        wait_idle(page, 900)
        page.locator("button", has_text="Predict Performance").first.click()
        page.wait_for_selector(".result-banner", timeout=20000)
        wait_idle(page, 1500)
        assert_no_errors(page, "Predict Result (Needs Support)")
        scroll_main_to(page, 1280)
        page.screenshot(path=str(OUT_DIR / "04_whatif_and_suggestions.png"), full_page=False)

        # 5. Data & EDA
        click_nav(page, "Data & EDA")
        wait_idle(page, 1600)
        assert_no_errors(page, "Data & EDA")
        page.screenshot(path=str(OUT_DIR / "05_data_eda.png"), full_page=False)

        # 6. Model Evaluation
        click_nav(page, "Model Evaluation")
        wait_idle(page, 1600)
        assert_no_errors(page, "Model Evaluation")
        page.screenshot(path=str(OUT_DIR / "06_model_evaluation.png"), full_page=False)

        # 7. About Project
        click_nav(page, "About Project")
        wait_idle(page, 1200)
        assert_no_errors(page, "About Project")
        page.screenshot(path=str(OUT_DIR / "07_about_project.png"), full_page=False)

        browser.close()

    print("\nAll refined genuine screenshots saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
