"""Serve each module's generated analyst page to Chromium with all external requests prohibited."""

from __future__ import annotations

from pathlib import Path

import pytest

from qfin_agent.demo import Demo


def _chromium(playwright, sync_api):
    try:
        return playwright.chromium.launch()
    except sync_api.Error:
        found = sorted((Path.home() / ".cache/ms-playwright").glob("chromium-*/chrome-linux*/chrome"))
        if not found:
            pytest.skip("Chromium is not installed")
        return playwright.chromium.launch(executable_path=found[-1])


@pytest.fixture(scope="module")
def browser(demo: Demo):  # noqa: ARG001 - Playwright's event loop must start after the demo has used asyncio.run.
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as playwright:
        chromium = _chromium(playwright, sync_api)
        yield chromium
        chromium.close()


@pytest.fixture
def page(browser, demo: Demo):
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    problems: list[str] = []
    page.on("pageerror", lambda e: problems.append(str(e)))
    page.on("console", lambda m: problems.append(m.text) if m.type == "error" else None)
    page.on("request", lambda r: problems.append(r.url) if not r.url.startswith("file:") else None)
    page.goto((demo.folder / "index.html").as_uri())
    yield page
    page.close()
    assert problems == []


@pytest.fixture(scope="module")
def workspace_url(tmp_path_factory):
    import socket
    import threading
    import time

    import uvicorn

    from qfin_agent.api import create_app

    app = create_app(tmp_path_factory.mktemp("browser-service"))
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", ws="none"))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        host, port = sock.getsockname()
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            start = time.monotonic()
            while not server.started and thread.is_alive() and time.monotonic() - start < 25:
                time.sleep(0.02)
            assert server.started
            yield f"http://{host}:{port}"
        finally:
            server.should_exit = True
            thread.join(10)
