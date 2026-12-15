import json

import pytest

from solarian_base.commands import base as base_cmd
from solarian_base.commands.base import BaseCloudCommand


class FakeClient:
    """Answers the train and runs endpoints from canned pages, recording what was posted."""

    url = "http://base.test"

    def __init__(self, job_pages=(), log_pages=()):
        self.posts: list[tuple[str, dict]] = []
        self.gets: list[tuple[str, dict]] = []
        self.job_pages = list(job_pages)
        self.log_pages = list(log_pages)

    def require_token(self):
        pass

    def post(self, path, body=None, **kwargs):
        self.posts.append((path, body))
        return {"id": "job-1", "label": body["config_name"], "run": "run1", "status": "queued",
                "url": "http://base.test/runs/run1"}

    def get(self, path, params=None, **kwargs):
        self.gets.append((path, params or {}))
        if path.startswith("train-jobs/"):
            return self.job_pages.pop(0)
        if path.endswith("/logs/"):
            return self.log_pages.pop(0)
        if path == "runs/":
            return [{"id": "run1", "state": "finished", "runtime_s": 75.0, "name": "smoke"}]
        raise AssertionError(path)


@pytest.fixture
def run_command(monkeypatch):
    monkeypatch.setattr(base_cmd, "linked_project_id", lambda start=None: "proj-1")
    monkeypatch.setattr(base_cmd.time, "sleep", lambda s: None)

    def run(argv, client, deployment=None):
        monkeypatch.setattr(base_cmd, "BaseClient", lambda: client)
        monkeypatch.setattr(base_cmd.sys, "argv", ["solarian", "base", *argv])
        command = BaseCloudCommand()
        rest = [a for a in argv if not a.startswith("--conf")]
        if "--conf" in argv:
            rest.pop(rest.index(argv[argv.index("--conf") + 1]))
        command.parse_args(rest)
        monkeypatch.setattr(command, "_ensure_deployment", lambda **kw: deployment or {"id": "dep-1"})
        command.handle(None)

    return run


def test_train_takes_conf_from_solarians_own_flag(run_command, capsys):
    client = FakeClient()
    run_command(["train", "--conf", "conf/training/tiny", "steps=10", "--gpu-type", "A100", "--no-follow"], client)
    path, body = client.posts[0]
    assert path == "projects/proj-1/train/"
    assert body == {
        "config_name": "tiny", "overrides": ["steps=10"], "gpu_type": "A100", "gpus": None,
        "deployment": "dep-1",
    }
    assert "run1" in capsys.readouterr().out


def test_train_maps_datasets_to_base_refs(run_command):
    client = FakeClient()
    run_command(["train", "train-tiny.yaml", "--dataset", "dataset_path=ab12@v3", "--no-deploy", "--json"], client)
    _, body = client.posts[0]
    assert body["config_name"] == "train-tiny"
    assert body["overrides"] == ["++dataset_path=base://datasets/ab12@v3"]
    assert "deployment" not in body


def test_train_follows_launch_then_the_run_logs(run_command, capsys):
    client = FakeClient(
        job_pages=[
            {"id": "job-1", "status": "launching", "launcher_log": "building image\n", "run": "run1"},
            {"id": "job-1", "status": "running", "launcher_log": "building image\nlaunched\n", "run": "run1"},
        ],
        log_pages=[
            {"lines": [{"stream": "stdout", "text": "step 1"}], "last_seq": 0, "more": False, "state": "running"},
            {"lines": [{"stream": "stdout", "text": "step 2"}], "last_seq": 1, "more": False, "state": "finished"},
        ],
    )
    run_command(["train", "train-tiny"], client)
    captured = capsys.readouterr()
    assert captured.out.splitlines() == ["step 1", "step 2"]
    assert captured.err.count("building image") == 1
    assert "launched" in captured.err and "Run run1 finished." in captured.err
    assert client.gets[-2:] == [("runs/run1/logs/", {"limit": 200}), ("runs/run1/logs/", {"after": 0})]


def test_train_reports_a_failed_launch(run_command, capsys):
    client = FakeClient(job_pages=[
        {"id": "job-1", "status": "failed", "launcher_log": "", "error_message": "no GPU", "run": "run1"},
    ])
    with pytest.raises(SystemExit):
        run_command(["train", "train-tiny"], client)
    assert "no GPU" in capsys.readouterr().err


def test_runs_ls_scopes_to_the_linked_project(run_command, capsys):
    client = FakeClient()
    run_command(["runs", "ls", "--json"], client)
    assert client.gets == [("runs/", {"limit": 20, "project": "proj-1"})]
    assert json.loads(capsys.readouterr().out)[0]["id"] == "run1"


def test_conf_from_argv():
    assert base_cmd._conf_from_argv(["solarian", "base", "train", "--conf", "conf/x"]) == "conf/x"
    assert base_cmd._conf_from_argv(["solarian", "--conf=conf/y", "base", "train"]) == "conf/y"
    assert base_cmd._conf_from_argv(["solarian", "base", "train", "x"]) is None


class EndpointClient(FakeClient):
    """Answers the endpoints API: a start that comes up after one poll."""

    def __init__(self, pages):
        super().__init__()
        self.pages = list(pages)

    def post(self, path, body=None, **kwargs):
        self.posts.append((path, body))
        return {**self.pages[0], "status": "starting"}

    def get(self, path, params=None, **kwargs):
        self.gets.append((path, params or {}))
        return self.pages.pop(0)


def _endpoint(status, url=None, log=""):
    return {"id": "ep-12345678", "status": status, "kind": "policy", "servable": "umi_pnp",
            "url_key": "pnp_policy_server_url", "url": url, "launcher_log": log, "error_message": ""}


def test_start_serves_a_checkpoint_and_names_the_key_the_robot_gets(run_command, capsys):
    url = "https://ws--sb-pnp.modal.run"
    client = EndpointClient([_endpoint("starting", log="building image\n"), _endpoint("running", url)])

    run_command(["endpoints", "start", "umi_pnp", "--checkpoint", "job-1:/outputs/x/latest.ckpt",
                 "--min-containers", "1", "--", "--device", "cuda"], client)

    path, body = client.posts[0]
    assert path == "projects/proj-1/endpoints/"
    assert body == {
        "servable": "umi_pnp", "args": ["--device", "cuda"], "train_job": "job-1",
        "checkpoint_path": "/outputs/x/latest.ckpt", "min_containers": 1, "deployment": "dep-1",
    }
    out = capsys.readouterr()
    assert "building image" in out.err
    assert f"pnp_policy_server_url: {url}" in out.out


def test_start_reports_a_failed_endpoint(run_command, capsys):
    client = EndpointClient([{**_endpoint("failed"), "error_message": "no GPU"}])
    with pytest.raises(SystemExit):
        run_command(["endpoints", "start", "bbox_tracker", "--no-deploy"], client)
    assert "no GPU" in capsys.readouterr().err
    assert "deployment" not in client.posts[0][1]


def test_endpoints_ls_scopes_to_the_linked_project(run_command, capsys):
    client = EndpointClient([[_endpoint("running", "https://u")]])
    run_command(["endpoints", "ls", "--kind", "policy"], client)
    assert client.gets == [("endpoints/", {"project_id": "proj-1", "kind": "policy"})]
    assert "https://u" in capsys.readouterr().out


def test_models_ls_lists_checkpoints_with_what_serves_them(run_command, capsys):
    client = EndpointClient([[{
        "train_job": "3f2a9c1e-0000", "job_label": "umi_pick", "size_bytes": 3 * 1024 ** 3,
        "path": "/outputs/pick/checkpoints/latest.ckpt", "endpoints": [{"servable": "umi_pnp"}],
    }]])
    run_command(["models", "ls", "--all"], client)
    assert client.gets == [("models/", {})]
    out = capsys.readouterr().out
    assert "3f2a9c1e" in out and "3.0GB" in out and "serving: umi_pnp" in out


class FakeRegionsClient(FakeClient):
    regions = [
        {"code": "southamerica-east1", "name": "São Paulo", "hosts_relays": True,
         "probe_host": "probe.sa", "probe_port": 5599},
        {"code": "us-east4", "name": "Virginia", "hosts_relays": True, "probe_host": "probe.us", "probe_port": 5599},
        {"code": "europe-west2", "name": "London", "hosts_relays": True, "probe_host": "", "probe_port": 5599},
    ]

    def __init__(self):
        super().__init__()
        self.patches: list[tuple[str, dict]] = []

    def get(self, path, params=None, **kwargs):
        assert path == "regions/"
        return self.regions

    def post(self, path, body=None, **kwargs):
        self.posts.append((path, body))
        return {"latencies": body["results"], "suggested_region": "southamerica-east1", "default_region": None}

    def patch(self, path, body=None, **kwargs):
        self.patches.append((path, body))


def test_ping_regions_reports_round_trips_and_sets_the_suggested_region(run_command, monkeypatch, capsys):
    measured = {"probe.sa": {"rtt_ms": 21.5, "samples": 10, "lost": 0},
                "probe.us": {"rtt_ms": None, "samples": 0, "lost": 10}}
    monkeypatch.setattr(base_cmd, "_round_trips", lambda host, port, count: measured[host])
    client = FakeRegionsClient()

    run_command(["ping-regions", "--source", "carrasco", "--set"], client)

    (path, body), = client.posts
    assert path == "projects/proj-1/region-latencies/"
    assert body["source"] == "carrasco"
    assert [r["region"] for r in body["results"]] == ["southamerica-east1", "us-east4"], "a region with no probe is skipped"
    assert client.patches == [("projects/proj-1/", {"default_region": "southamerica-east1"})]
    out = capsys.readouterr().out
    assert "21.5 ms" in out and "unreachable" in out
    assert "southamerica-east1 (set)" in out


def test_round_trips_time_echoes_off_a_probe():
    import socketserver
    import threading

    class Echo(socketserver.BaseRequestHandler):
        def handle(self):
            while data := self.request.recv(1):
                self.request.sendall(data)

    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Echo) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        measured = base_cmd._round_trips("127.0.0.1", server.server_address[1], 5)
        server.shutdown()

    assert (measured["samples"], measured["lost"]) == (5, 0)
    assert measured["rtt_ms"] < 50
    assert base_cmd._round_trips("127.0.0.1", 1, 3) == {"rtt_ms": None, "samples": 0, "lost": 3}
