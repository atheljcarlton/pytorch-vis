"""Optional integration test against local Chrome, including offline WebGL playback."""

import socket
import threading
import time

import pytest
import uvicorn

import pytorch_vis as pv
from pytorch_vis.presets import PRESETS


@pytest.fixture
def url():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        config = uvicorn.Config(pv.create_app(), log_level="error")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(100):
                if server.started:
                    break
                time.sleep(0.05)
            assert server.started
            yield f"http://127.0.0.1:{sock.getsockname()[1]}"
        finally:
            server.should_exit = True
            thread.join(timeout=5)


def test_ide_and_snapshot(url, tmp_path):
    playwright = pytest.importorskip("playwright.sync_api")
    source = PRESETS[1]["code"]
    static = pv.export_html(pv.run_live_code(source)["trace"], tmp_path / "trace.html", code=source)
    errors = []
    with playwright.sync_playwright() as pw:
        try:
            browser = pw.chromium.launch(
                channel="chrome", headless=True, args=["--enable-unsafe-swiftshader"]
            )
        except playwright.Error as exc:
            if "not found" in str(exc):
                pytest.skip("Chrome is not installed")
            raise
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.set_default_timeout(10000)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(url)
        page.wait_for_selector(".op-pill.active")
        assert "1 + 10" in page.inner_text("#tab-inspect")
        page.locator("#flat-index").fill("6")
        page.locator("#flat-index").press("Enter")
        page.locator("#flat-index").blur()
        page.wait_for_function(
            "document.querySelector('#tab-inspect').innerText.includes('2 + 30')"
        )
        page.click("[data-tab=layout]")
        page.fill("#custom-shape", "2,2,3")
        page.click("#apply-shape")
        page.select_option("#direction-2", "Z")
        page.fill("#slice", "1,*")
        page.click("#apply-axes")
        page.select_option("#view", "storage")
        page.click("[data-tab=inspect]")
        assert page.input_value("#flat-index") == "6"
        page.click("#stage-next")
        page.wait_for_function("document.getElementById('t-scrubber').value==='667'")
        page.click("#frame-prev")
        page.wait_for_function("Number(document.querySelector('#t-scrubber').value)<667")
        page.click("#reverse")
        page.click("#btn-play")
        page.wait_for_function("Number(document.querySelector('#t-scrubber').value)<600")
        page.click("#btn-play")
        page.select_option("#view", "nested")
        page.locator("#t-scrubber").press("End")
        page.wait_for_function("document.getElementById('t-readout').innerText==='1.00'")
        canvas = page.locator("#gl-canvas")
        page.wait_for_timeout(500)
        before = canvas.screenshot()
        rect = canvas.bounding_box()
        x, y = rect["x"] + rect["width"] / 2, rect["y"] + rect["height"] / 2
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x + 120, y + 50, steps=8)
        page.mouse.up()
        page.wait_for_timeout(400)
        assert before != canvas.screenshot()
        page.click("#btn-iso")
        page.click("#btn-fit")
        page.click("#btn-ortho")
        page.uncheck("#chk-live")
        page.select_option("#snap-limit", "512")
        page.fill("#code-editor", "a=torch.arange(4096.)\nb=a*2")
        page.click("#btn-run")
        page.wait_for_function(
            "document.querySelector('#tensor-select').innerText.includes('4096')"
        )
        page.locator(".op-pill").last.click()
        page.click("#btn-play")
        page.fill("#flat-index", "17")
        page.locator("#flat-index").blur()
        assert "mul" in page.inner_text("#stat-op")
        page.click("#fetch-page")

        page.wait_for_function(
            "document.querySelector('#tab-inspect').textContent.includes('[17]  =  34')"
        )
        page.click("[data-tab=graph]")
        page.wait_for_selector(".branch .branch")
        page.select_option("#preset-select", "einsum")
        page.wait_for_function(
            "document.querySelector('#tensor-select').innerText.includes('chain')"
        )
        page.select_option(
            "#tensor-select", index=page.locator("#tensor-select option").count() - 1
        )
        page.click("#run-einsum")
        page.wait_for_selector("#close-contraction")
        assert "einsum" in page.inner_text("#stat-op")
        page.click("#term-next")
        page.wait_for_function("document.getElementById('math-step').textContent.includes(' / 12')")
        page.click("#close-contraction")
        page.goto(static.as_uri())
        page.wait_for_selector(".op-pill.active")
        assert "CONTRACTION" in page.inner_text("#tab-inspect")
        assert page.locator("#btn-run").is_disabled()
        assert (
            page.evaluate("document.querySelector('#gl-canvas').getContext('webgl2').getError()")
            == 0
        )
        assert not errors, errors
        browser.close()
