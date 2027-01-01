"""Native HTTP transport, session recovery, and recording lifecycle."""

import json
import threading
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

import pytest

from anasim.local import DISCONNECT_SECONDS, LocalServer

OPENER = build_opener(ProxyHandler({}))


@pytest.fixture
def server(tmp_path):
    with LocalServer(recordings_dir=tmp_path) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join(timeout=5)
            assert not thread.is_alive()


def request(server, kind, *, client="browser", **fields):
    body = json.dumps({"type": kind, "client": client, **fields}).encode()
    req = Request(server.url + "api", body, {"Content-Type": "application/json", "Origin": server.origin})
    with OPENER.open(req, timeout=5) as response:
        return json.load(response)


def test_native_session_recovers_waveforms_controls_and_recording(server, tmp_path):
    with OPENER.open(server.url) as page:
        assert b"app.js" in page.read()
    with OPENER.open(server.url + "runtime.json") as runtime:
        assert json.load(runtime) == {"backend": "native"}
    assert request(server, "init")[0]["type"] == "ready"
    created = request(server, "create", params={"mode": "awake"})
    assert created[1]["snap"]["controls"]["airway"] == "None"
    # Unchanged native polls omit controls; live commands resend updated controls.
    assert request(server, "poll")[0]["snap"]["controls"] is None
    rate_reply = request(server, "cmd", id=10, name="drug_rate", args={"key": "propofol", "rate": 100})
    assert rate_reply[1]["snap"]["controls"]["drugs"]["propofol"]["rate"] == pytest.approx(100.0)
    assert request(server, "poll")[0]["snap"]["controls"] is None
    request(server, "cmd", id=11, name="drug_rate", args={"key": "propofol", "rate": 0})
    request(server, "cmd", id=1, name="record", args={"active": True})
    mask_reply = request(server, "cmd", id=2, name="airway", args={"mode": "Mask"})
    assert [msg["type"] for msg in mask_reply] == ["result", "tick"]
    assert mask_reply[1]["snap"]["controls"]["airway"] == "Mask"
    request(server, "cmd", id=3, name="run", args={"running": True})
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        snap = request(server, "poll")[0]["snap"]
        if snap["time"] >= 0.15:
            break
        time.sleep(0.02)
    assert snap["time"] >= 0.15
    assert snap["waves"]["ecg"]
    assert snap["recording"]
    old_session = server.session

    restored = request(server, "init", client="reloaded")
    snap = restored[2]["snap"]
    assert server.session is old_session
    assert not snap["running"] and not snap["recording"]
    assert snap["controls"]["airway"] == "Mask"
    assert len(snap["waves"]["ecg"]) >= 15
    assert not old_session.engine.recorder.is_recording
    assert len(list(tmp_path.glob("*.csv"))) == 1
    assert len(next(tmp_path.glob("*.csv")).read_text().splitlines()) >= 2
    with pytest.raises(HTTPError, match="409"):
        request(server, "cmd", id=4, name="run", args={"running": True})

    request(server, "cmd", client="reloaded", id=5, name="record", args={"active": True})
    # Local recordings are kept on disk only, not also sent for download.
    assert request(server, "cmd", client="reloaded", id=6, name="record", args={"active": False})[0]["value"] is None
    assert len(list(tmp_path.glob("*.csv"))) == 2
    request(server, "cmd", client="reloaded", id=7, name="record", args={"active": True})
    request(server, "detach", client="reloaded")
    assert not server.session.engine.recorder.is_recording


def test_disconnect_timeout_and_shutdown_finish_recordings(tmp_path):
    assert DISCONNECT_SECONDS >= 60
    with LocalServer(recordings_dir=tmp_path) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            request(server, "init")
            request(server, "create", params={})
            request(server, "cmd", id=1, name="record", args={"active": True})
            with server.lock:
                # Background-tab timer throttling (~30 s gap) must not drop the active session.
                server.last_seen -= 30
                server.last_tick -= 1
                server.service_actions()
                assert server.client == "browser"
                assert server.session is not None
                assert server.session.engine.recorder.is_recording

                server.last_seen -= DISCONNECT_SECONDS
                server.last_tick -= 1
                server.service_actions()
                assert server.client is None
                assert not server.session.engine.recorder.is_recording
            request(server, "init")
            request(server, "cmd", id=2, name="record", args={"active": True})
        finally:
            server.shutdown()
            thread.join(timeout=5)
            assert not thread.is_alive()
    assert server.session is not None
    assert not server.session.engine.recorder.is_recording
    assert len(list(tmp_path.glob("*.csv"))) == 2


def test_case_debrief_survives_a_native_page_reload(server):
    request(server, "init")
    request(server, "create", params={"scenario_id": "induction_tiva", "practice_mode": "independent"})
    request(server, "cmd", id=1, name="case_hint")
    report = request(server, "cmd", id=2, name="case_finish")[0]["value"]["debrief"]
    restored = request(server, "init", client="reloaded-case")
    snap = restored[2]["snap"]
    assert snap["scenario"]["debrief"] == report
    assert snap["ended"] and not snap["running"]
    assert report["hints_used"] == 1


def test_local_server_rejects_cross_origin_and_unscoped_requests(server):
    for req, expected_status in (
        (Request(server.origin + "/runtime.json"), 404),
        (Request(server.url + "api", b'{}', {"Content-Type": "application/json", "Origin": "https://example.com"}), 403),
        (Request(server.url + "api", b'{}', {"Content-Type": "text/plain"}), 403),
        (Request(server.url + "runtime.json", headers={"Host": "example.com"}), 404),
        (Request(server.url + "../pyproject.toml"), 404),
    ):
        with pytest.raises(HTTPError) as err:
            OPENER.open(req, timeout=3)
        assert err.value.code == expected_status


def test_local_server_rejects_oversized_malformed_and_missing_client_posts(server):
    headers = {"Content-Type": "application/json", "Origin": server.origin}
    oversized = b'{"type":"init","client":"browser","pad":"' + (b"x" * 65537) + b'"}'
    for body in (
        oversized,
        b"{not-valid-json",
        b"[1, 2, 3]",
        b'{"type": "init"}',
    ):
        req = Request(server.url + "api", body, headers)
        with pytest.raises(HTTPError) as err:
            OPENER.open(req, timeout=3)
        assert err.value.code == 400
