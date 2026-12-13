"""Check the reviewer route, local assets and privacy boundaries without a camera."""
import queue
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1] / "poseguard_backend"
sys.path.insert(0, str(BACKEND))

from backend_api import BackendState, create_app


class DashboardMarkup(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.assets = []
        self.robots = None

    def handle_starttag(self, tag, attrs):
        props = dict(attrs)
        if "id" in props:
            self.ids.append(props["id"])
        if "src" in props:
            self.assets.append(props["src"])
        if tag == "link" and props.get("rel") == "stylesheet":
            self.assets.append(props["href"])
        if tag == "meta" and props.get("name") == "robots":
            self.robots = props.get("content")


def test_reviewer_assets_and_live_bindings():
    app = create_app(BackendState(), queue.Queue(), reviewer_dashboard_dir=str(BACKEND / "reviewer_dashboard"))
    with TestClient(app) as client:
        response = client.get("/dashboard")
        assert response.status_code == 200
        assert response.url.path == "/reviewer/"
        markup = DashboardMarkup()
        markup.feed(response.text)
        assert markup.robots == "noindex,nofollow"
        assert len(markup.ids) == len(set(markup.ids))
        assert set(markup.assets) == {"./app.js", "./styles.css"}
        for asset in markup.assets:
            assert client.get(response.url.join(asset)).status_code == 200
        script = client.get("/reviewer/app.js").text
        assert client.get("/api/v1/model").json() == {"enabled": False}

    bindings = set(re.findall(r"\b(?:byId|text|latency|canvasContext|status)\('([^']+)'", script))
    assert {"skeletonCanvas", "probabilityCanvas", "eventsTableBody", "modelVersion", "modelSha"} <= bindings
    assert {"chartSelection", "historyLimit", "scoreAge", "reviewQueue"} <= bindings
    assert bindings <= set(markup.ids)
    # Untrusted event fields must remain text, and source paths must stay out of the UI.
    for forbidden in ("innerHTML", "insertAdjacentHTML", "video_path", "bundle_path"):
        assert forbidden not in script
