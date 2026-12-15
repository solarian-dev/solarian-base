"""The solarian_base tracking backend, against a recording stand-in for the API."""

import math
import sys

import pytest

from solarian.tracking.tracker import RunSpec
from solarian_base import tracker as tracker_mod
from solarian_base.client import BaseError
from solarian_base.tracker import LineCollector, SolarianBaseTracker, flatten_values, jsonable


class FakeScalar:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class FakeVector:
    def item(self):
        raise ValueError("only one element tensors can be converted")


def test_flatten_values_keeps_numbers_only():
    values = {"loss": FakeScalar(0.5), "ok": True, "nan": math.nan, "vec": FakeVector(),
              "img": object(), "val": {"loss": 1, "acc": FakeScalar(math.inf)}}
    assert flatten_values(values) == {"loss": 0.5, "ok": 1, "nan": None, "val/loss": 1, "val/acc": None}


def test_jsonable_handles_paths_tuples_and_nan():
    from pathlib import Path

    assert jsonable({"p": Path("/x"), "t": (1, math.nan), "s": FakeScalar(2)}) == {"p": "/x", "t": [1, None], "s": 2}


def test_line_collector_collapses_carriage_returns(monkeypatch):
    lines = []
    collector = LineCollector("stdout", lambda stream, text: lines.append(text))
    collector.write("hello\nepoch 0:  10%|#\r")
    collector.write("epoch 0:  50%|#####\r")
    collector.tick(now=100.0)
    collector.write("epoch 0: 100%|##########\n")
    collector.write("tail")
    collector.close()
    assert lines == ["hello", "epoch 0:  50%|#####", "epoch 0: 100%|##########", "tail"]


class FakeClient:
    def __init__(self):
        self.posts = []
        self.down = False
        self.open_error = None
        self.token = "sol_x"

    def require_token(self):
        pass

    def post(self, path, body=None, timeout=None):
        if self.down and (path.endswith("/stream/") or path == "runs/"):
            raise BaseError("down")
        if self.open_error and path == "runs/":
            raise self.open_error
        self.posts.append((path, body))
        if path == "runs/":
            return {"id": body["id"], "url": f"http://base/runs/{body['id']}"}
        return {}


class FakeMonitor:
    def __init__(self, samples=()):
        self.samples = list(samples)

    def sample(self):
        return self.samples.pop(0) if self.samples else {}


@pytest.fixture
def client(monkeypatch):
    fake = FakeClient()
    monkeypatch.setattr(tracker_mod, "BaseClient", lambda: fake)
    monkeypatch.setattr(tracker_mod, "SystemMonitor", FakeMonitor)
    monkeypatch.setattr(tracker_mod, "linked_project_id", lambda start=None: "proj-1")
    monkeypatch.setattr(tracker_mod, "FLUSH_INTERVAL_S", 0.05)
    monkeypatch.delenv("SOLARIAN_RUN_ID", raising=False)
    return fake


def streamed(client, key):
    return [item for path, body in client.posts if path.endswith("/stream/") for item in body[key]]


def test_tracker_opens_streams_and_finishes(client, capsys):
    stdout = sys.stdout
    run = SolarianBaseTracker(RunSpec(project="umi", name="smoke", tags=["a"], config={"lr": 0.1}))
    assert len(run.run_id) == 8 and run.url == f"http://base/runs/{run.run_id}"
    path, body = client.posts[0]
    assert path == "runs/" and body["project"] == "proj-1" and body["name"] == "smoke"

    run.log({"loss": 1.0}, step=None)
    run.log({"loss": 0.5}, step=10)
    run.log({"loss": 0.4}, step=None)
    run.update_summary({"best": 0.4})
    print("visible line")
    run.finish(0)

    assert sys.stdout is stdout
    assert [(h["step"], h["values"]) for h in streamed(client, "history")] == [
        (0, {"loss": 1.0}), (10, {"loss": 0.5}), (11, {"loss": 0.4})]
    assert "visible line" in [line["text"] for line in streamed(client, "logs")]
    assert any(body.get("summary") == {"best": 0.4} for path, body in client.posts if path.endswith("/stream/"))
    assert client.posts[-1] == (f"runs/{run.run_id}/finish/", {"exit_code": 0})
    assert "visible line" in capsys.readouterr().out


def test_machine_samples_go_out_at_the_latest_step(client, monkeypatch):
    idle, busy = {"system/gpu.0.gpu": 0.0}, {"system/gpu.0.gpu": 97.0}
    monkeypatch.setattr(tracker_mod, "SystemMonitor", lambda: FakeMonitor([idle]))
    run = SolarianBaseTracker(RunSpec(name="r"))
    import time
    time.sleep(0.2)  # the flush thread's first pass samples; the next is SYSTEM_INTERVAL_S away
    run.log({"loss": 1.0}, step=7)
    run._monitor = FakeMonitor([busy])
    run._sample_system()
    run.finish(0)
    rows = [(h["step"], h["values"]) for h in streamed(client, "history")]
    assert rows == [(0, idle), (7, {"loss": 1.0}), (7, busy)]


def test_a_failing_machine_sample_does_not_stop_the_stream(client, monkeypatch, capsys):
    class Broken:
        def sample(self):
            raise OSError("no /proc")

    monkeypatch.setattr(tracker_mod, "SystemMonitor", Broken)
    run = SolarianBaseTracker(RunSpec(name="r"))
    run._sample_system()
    run.log({"loss": 1.0}, step=0)
    run.finish(0)
    assert [h["values"] for h in streamed(client, "history")] == [{"loss": 1.0}]
    assert "system metrics failed" in capsys.readouterr().err


def test_the_real_monitor_samples_this_machine():
    from solarian_base.system_metrics import SystemMonitor

    sample = SystemMonitor().sample()
    assert {"system/cpu", "system/memory", "system/network.sent"} <= set(sample)
    assert all(key.startswith("system/") for key in sample)


def test_tracker_retries_without_duplicating(client, monkeypatch):
    monkeypatch.setattr(tracker_mod, "FINISH_TIMEOUT_S", 5.0)
    run = SolarianBaseTracker(RunSpec(name="r"))
    client.down = True
    for i in range(5):
        run.log({"x": i}, step=i)
    import time
    time.sleep(0.2)
    client.down = False
    run.finish(1)
    seqs = [h["seq"] for h in streamed(client, "history")]
    assert seqs == [0, 1, 2, 3, 4]
    assert client.posts[-1] == (f"runs/{run.run_id}/finish/", {"exit_code": 1})


def test_base_down_at_start_delays_the_run_instead_of_failing(client, monkeypatch, capsys):
    monkeypatch.setattr(tracker_mod, "FINISH_TIMEOUT_S", 5.0)
    client.down = True
    run = SolarianBaseTracker(RunSpec(name="late"))
    assert run.url is None
    run.log({"x": 1.0}, step=0)
    print("before Base came back")
    client.down = False
    run.finish(0)

    paths = [path for path, _ in client.posts]
    assert paths[0] == "runs/" and client.posts[0][1]["id"] == run.run_id
    assert paths[-1] == f"runs/{run.run_id}/finish/"
    assert [h["values"] for h in streamed(client, "history")] == [{"x": 1.0}]
    assert "before Base came back" in [line["text"] for line in streamed(client, "logs")]
    assert "cannot reach Base" in capsys.readouterr().err


def test_a_rejected_run_fails_at_start(client):
    client.open_error = BaseError("Invalid, expired or revoked token.", status=401)
    with pytest.raises(BaseError, match="revoked"):
        SolarianBaseTracker(RunSpec(name="r"))


def test_job_run_id_wins(client, monkeypatch):
    monkeypatch.setenv("SOLARIAN_RUN_ID", "job00001")
    run = SolarianBaseTracker(RunSpec(name="r", id="wandb-id"))
    assert client.posts[0][1]["id"] == "job00001"
    run.finish(0)


def test_forward_env_needs_login_and_link(monkeypatch, tmp_path):
    monkeypatch.setenv("SOLARIAN_HOME", str(tmp_path))
    monkeypatch.delenv("SOLARIAN_TOKEN", raising=False)
    monkeypatch.delenv("SOLARIAN_RUN_ID", raising=False)
    with pytest.raises(ValueError, match="login"):
        SolarianBaseTracker.forward_env()
    monkeypatch.setenv("SOLARIAN_TOKEN", "sol_abc")
    monkeypatch.setenv("SOLARIAN_PROJECT_ID", "p1")
    monkeypatch.setenv("SOLARIAN_BASE_URL", "http://base:8000/")
    assert SolarianBaseTracker.forward_env() == {
        "SOLARIAN_BASE_URL": "http://base:8000", "SOLARIAN_TOKEN": "sol_abc", "SOLARIAN_PROJECT_ID": "p1",
    }


def test_registered_as_a_tracker():
    from solarian.tracking import discover_trackers

    assert discover_trackers()["solarian_base"] is SolarianBaseTracker
