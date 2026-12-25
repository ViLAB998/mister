import re

from fakes import FakeChecks, FakeForecasts, FakeModels, FakeProjections
from fastapi.testclient import TestClient
import pytest

from mister.adapters.inbound.main import build_app
from webapp.main import with_web_app


@pytest.fixture
def client():
    app = with_web_app(build_app(FakeForecasts(), FakeModels(), FakeProjections(), FakeChecks()))
    return TestClient(app, base_url="http://127.0.0.1:8000")


def test_the_web_app_is_served_at_the_root(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert '<script type="module" src="/static/app.js">' in response.text


@pytest.mark.parametrize(
    "path",
    [
        "/static/app.js",
        "/static/i18n.js",
        "/static/vendor/preact.js",
        "/static/vendor/hooks.js",
        "/static/vendor/htm.js",
    ],
)
def test_scripts_are_served_as_javascript(client, path):
    response = client.get(path)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/javascript")


def test_every_module_the_page_imports_is_mapped(client):
    page = client.get("/").text
    app = client.get("/static/app.js").text

    for module in ("preact", "preact/hooks", "htm"):
        assert f'from "{module}"' in app
        assert f'"{module}":' in page


def test_the_app_only_calls_endpoints_of_the_api(client):
    app = client.get("/static/app.js").text
    paths = set(client.get("/openapi.json").json()["paths"])

    for path in (
        "/predictions",
        "/projections",
        "/lineup",
        "/auction/prices",
        "/models",
        "/checks",
    ):
        assert f"api(`{path}" in app or f'api("{path}' in app
        assert path in paths
    assert "/auction/advice" in app
    assert "/auction/similar/" in app


def test_the_api_and_the_mcp_server_still_answer(client):
    assert client.get("/models").status_code == 200
    with client:
        response = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "1"},
                },
            },
            headers={"Accept": "application/json, text/event-stream"},
        )
    assert response.status_code == 200


def test_the_api_alone_does_not_serve_the_web_app():
    client = TestClient(build_app(FakeForecasts(), FakeModels(), FakeProjections(), FakeChecks()))

    assert client.get("/static/app.js").status_code == 404


def languages(source):
    blocks = re.findall(r"^  (\w+): \{(.*?)^  \},", source, flags=re.MULTILINE | re.DOTALL)
    return {
        code: set(re.findall(r'^\s+"([\w.]+)":', body, flags=re.MULTILINE))
        for code, body in blocks
    }


def test_both_languages_have_every_text(client):
    strings = languages(client.get("/static/i18n.js").text)
    app = client.get("/static/app.js").text
    used = set(re.findall(r'\bt\("([\w.]+)"', app))
    used |= set(re.findall(r'"([a-z]+\.[a-zA-Z]+)"\]', app))
    used |= {f"nav.{page}" for page in ("round", "season", "lineup", "auction", "check")}

    assert set(strings) == {"en", "it"}
    assert strings["en"] == strings["it"]
    assert used <= strings["en"]


@pytest.mark.parametrize("path", ["/", "/static/app.js", "/static/i18n.js"])
def test_the_browser_checks_for_a_newer_page_every_time(client, path):
    response = client.get(path)

    assert response.headers["cache-control"] == "no-cache"
    assert "etag" in response.headers or "last-modified" in response.headers
