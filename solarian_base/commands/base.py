"""``solarian base`` — this project on Solarian Base."""

from __future__ import annotations

import argparse
import getpass
import json
import re
import socket
import statistics
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

from solarian.cli import BaseCommand, CommandRegistry
from solarian_base.bundle import bundle_digest, bundle_files, write_bundle
from solarian_base.manifest import build_manifest
from solarian_base.client import (
    BaseClient,
    BaseError,
    clear_credentials,
    find_project_root,
    linked_project_id,
    load_credentials,
    read_link,
    save_credentials,
    write_link,
)


@CommandRegistry.register("base")
class BaseCloudCommand(BaseCommand):
    category = "Solarian Base"
    uses_config = False
    setup_modules = ()
    help = "Link, deploy, train and serve this project on Solarian Base."
    usage = "<action> [args]"
    description = """
    solarian is to Solarian Base what Next.js is to Vercel. Log in once, link
    the project directory to a Base project, then deploy it: a deployment is an
    immutable snapshot of the code that jobs run against. `train` deploys when
    the code changed, starts a training job on cloud GPUs with one of the
    project's training files, conf/training/<name>.yaml, and follows its run.
    `endpoints start` serves one of the project's services or policies (a conf
    with a server: block) on a cloud GPU, a policy from a checkpoint a Base
    training job wrote; `models ls` lists those checkpoints. `ping-regions`,
    run on the robot or on its network, times round trips to each region Base
    runs relays in and reports them, so Base can suggest the project's region.

    Credentials come from SOLARIAN_BASE_URL and SOLARIAN_TOKEN when set, else
    from ~/.solarian/auth.json (written by login). The link lives in
    .solarian/project.json (gitignored). Every action takes --json; agents
    have a walkthrough in the plugin's skills/deploy-and-train/SKILL.md.
    """
    options = {
        "login [--url URL] [--token TOKEN]": "Sign in through the browser, or store an existing token.",
        "logout": "Forget the stored token.",
        "whoami": "The signed-in user and the linked project.",
        "link [--project NAME|ID] [--create]": "Link this directory to a Base project.",
        "deploy [--force] [--no-wait]": "Upload the code as a new deployment, unless it is unchanged.",
        "env ls|add KEY [VALUE]|rm KEY": "Secrets injected into the project's jobs (WANDB_API_KEY, HF_TOKEN).",
        "manifest": "What a deployment of this directory contains: trainers, training files, servables, the robot.",
        "train NAME|--conf conf/training/NAME [overrides]": "Deploy if changed, train on cloud GPUs and follow the run.",
        "  --dataset KEY=ID": "Train on a Base dataset: the same as the override ++KEY=base://datasets/ID[@version].",
        "  --gpu-type T --gpus N": "Override the config's modal.gpu_type and modal.gpus.",
        "  --no-deploy --no-follow": "Use the current deployment; return once the job is queued.",
        "runs ls [--all] [--state S]": "This project's runs (every project with --all).",
        "runs show ID": "A run's state, tags, summary metrics and the job that launched it.",
        "runs logs ID [-f] [--tail N]": "A run's console output; -f follows it live.",
        "models ls [--all]": "Checkpoints this project's training jobs wrote (every project with --all).",
        "endpoints ls [--all] [--kind K] [--status S]": "Services and policies running on Base.",
        "endpoints start SERVABLE [--checkpoint JOB[:PATH]] [-- args]": "Deploy if changed and serve a conf with a server: block.",
        "  --gpu-type T --min-containers N --scaledown S": "GPU, containers kept warm, seconds idle before scaling to zero.",
        "endpoints stop|logs ID": "Take an endpoint down, or print its container logs.",
        "ping-regions [--count N] [--source NAME] [--no-report] [--set]": "Time round trips to each relay region from here; report them, and --set the project's region to the fastest.",
        "--json": "Print the result as JSON, for agents and scripts.",
    }
    examples = (
        "solarian base login",
        "solarian base link --project arm1 --create",
        "solarian base deploy",
        "solarian base env add WANDB_API_KEY",
        "solarian base train --conf conf/training/umi_pick_side_boxpool training.num_epochs=4",
        "solarian base train umi_pick --dataset task.dataset_mix.0.path=3f2a9c1e --gpu-type A100",
        "solarian base runs logs -f 1a2b3c4d",
        "solarian base endpoints start bbox_tracker",
        "solarian base endpoints start umi_target --checkpoint 3f2a9c1e",
        "solarian base endpoints ls",
        "solarian base ping-regions --source tienda-inglesa-carrasco --set",
        "solarian base whoami --json",
    )

    def parse_args(self, argv: list[str]) -> list[str]:
        parser = argparse.ArgumentParser(prog="solarian base")
        sub = parser.add_subparsers(dest="action", required=True)

        login = sub.add_parser("login")
        login.add_argument("--url", default=None)
        login.add_argument("--token", default=None)
        login.add_argument("--no-browser", action="store_true")

        sub.add_parser("logout")
        sub.add_parser("whoami")

        link = sub.add_parser("link")
        link.add_argument("--project", default=None)
        link.add_argument("--create", action="store_true")
        link.add_argument("--yes", "-y", action="store_true")

        deploy = sub.add_parser("deploy")
        deploy.add_argument("--force", action="store_true")
        deploy.add_argument("--no-wait", action="store_true")
        deploy.add_argument("--message", "-m", default=None)

        env = sub.add_parser("env")
        env_sub = env.add_subparsers(dest="env_action", required=True)
        env_sub.add_parser("ls")
        env_add = env_sub.add_parser("add")
        env_add.add_argument("key")
        env_add.add_argument("value", nargs="?", default=None)
        env_rm = env_sub.add_parser("rm")
        env_rm.add_argument("key")
        for env_action in env_sub.choices.values():
            env_action.add_argument("--json", action="store_true")

        manifest = sub.add_parser("manifest")
        manifest.add_argument("--conf-path", default="conf")
        manifest.add_argument("--root", default=None)

        train = sub.add_parser("train")
        train.add_argument("config", nargs="?", default=None)
        train.add_argument("overrides", nargs="*")
        train.add_argument("--dataset", action="append", default=[], metavar="KEY=ID")
        train.add_argument("--gpu-type", default=None)
        train.add_argument("--gpus", type=int, default=None)
        train.add_argument("--no-deploy", action="store_true")
        train.add_argument("--no-follow", action="store_true")
        train.add_argument("--message", "-m", default=None)

        runs = sub.add_parser("runs")
        runs_sub = runs.add_subparsers(dest="runs_action", required=True)
        runs_ls = runs_sub.add_parser("ls")
        runs_ls.add_argument("--all", action="store_true")
        runs_ls.add_argument("--state", default=None)
        runs_ls.add_argument("--limit", type=int, default=20)
        runs_show = runs_sub.add_parser("show")
        runs_show.add_argument("run_id")
        runs_logs = runs_sub.add_parser("logs")
        runs_logs.add_argument("run_id")
        runs_logs.add_argument("--follow", "-f", action="store_true")
        runs_logs.add_argument("--tail", type=int, default=200)
        for runs_action in runs_sub.choices.values():
            runs_action.add_argument("--json", action="store_true")

        models = sub.add_parser("models")
        models_sub = models.add_subparsers(dest="models_action", required=True)
        models_ls = models_sub.add_parser("ls")
        models_ls.add_argument("--all", action="store_true")
        models_ls.add_argument("--json", action="store_true")

        endpoints = sub.add_parser("endpoints")
        endpoints_sub = endpoints.add_subparsers(dest="endpoints_action", required=True)
        endpoints_ls = endpoints_sub.add_parser("ls")
        endpoints_ls.add_argument("--all", action="store_true")
        endpoints_ls.add_argument("--kind", choices=("service", "policy"), default=None)
        endpoints_ls.add_argument("--status", default=None)
        endpoints_start = endpoints_sub.add_parser("start")
        endpoints_start.add_argument("servable")
        endpoints_start.add_argument("--checkpoint", "-c", default=None, metavar="JOB[:PATH]")
        endpoints_start.add_argument("--gpu-type", default=None)
        endpoints_start.add_argument("--min-containers", type=int, default=None)
        endpoints_start.add_argument("--scaledown", type=int, default=None)
        endpoints_start.add_argument("--no-deploy", action="store_true")
        endpoints_start.add_argument("--no-wait", action="store_true")
        endpoints_start.add_argument("--message", "-m", default=None)
        for name in ("stop", "logs"):
            endpoints_sub.add_parser(name).add_argument("endpoint_id")
        for endpoints_action in endpoints_sub.choices.values():
            endpoints_action.add_argument("--json", action="store_true")

        ping = sub.add_parser("ping-regions")
        ping.add_argument("--count", type=int, default=10)
        ping.add_argument("--source", default=None)
        ping.add_argument("--no-report", action="store_true")
        ping.add_argument("--set", action="store_true")

        for action in sub.choices.values():
            action.add_argument("--json", action="store_true")
        server_args: list[str] = []
        if "--" in argv:
            split = argv.index("--")
            argv, server_args = argv[:split], argv[split + 1:]
        self.ns = parser.parse_args(argv)
        self.ns.server_args = server_args
        return []

    def handle(self, cfg) -> None:
        try:
            getattr(self, f"_{self.ns.action.replace('-', '_')}")()
        except BaseError as exc:
            if self.ns.json:
                print(json.dumps({"error": str(exc), "status": exc.status}))
            else:
                print(f"solarian base {self.ns.action}: {exc}", file=sys.stderr)
            sys.exit(1)

    def _out(self, payload, text: str) -> None:
        print(json.dumps(payload, indent=2, default=str) if self.ns.json else text)

    def _client(self) -> BaseClient:
        client = BaseClient()
        client.require_token()
        return client

    def _project_id(self) -> str:
        project_id = linked_project_id()
        if not project_id:
            raise BaseError("This directory is not linked. Run `solarian base link`.")
        return project_id

    # Auth

    def _login(self) -> None:
        url = (self.ns.url or load_credentials().url).rstrip("/")
        if self.ns.token:
            client = BaseClient(url=url, token=self.ns.token)
            user = client.get("users/me/")
            path = save_credentials(url, self.ns.token, user["username"])
            self._out({"user": user, "url": url}, f"Logged in to {url} as {user['username']} ({path}).")
            return

        client = BaseClient(url=url, token="")
        start = client.post("cli/login/", {"client_name": f"solarian CLI on {socket.gethostname()}"})
        if not self.ns.json:
            print(f"Open {start['verify_url']}\nand check that it shows the code {start['user_code']}.")
        if not self.ns.no_browser:
            webbrowser.open(start["verify_url"])
        deadline = time.monotonic() + start["expires_in"]
        while time.monotonic() < deadline:
            time.sleep(start["interval"])
            response = client.request("POST", "cli/login/poll/", json={"device_code": start["device_code"]})
            if response.status_code == 200:
                done = response.json()
                path = save_credentials(url, done["token"], done["user"]["username"])
                self._out({"user": done["user"], "url": url},
                          f"Logged in to {url} as {done['user']['username']} ({path}).")
                return
        raise BaseError("Login timed out. Run `solarian base login` again.")

    def _logout(self) -> None:
        removed = clear_credentials()
        self._out({"logged_out": removed}, "Logged out." if removed else "Not logged in.")

    def _whoami(self) -> None:
        client = self._client()
        user = client.get("users/me/")
        link = read_link()
        payload = {"url": client.url, "user": user, "project": link}
        text = f"{user['username']} on {client.url}"
        text += f"\nLinked to {link['projectName']} ({link['projectId']})" if link else "\nNot linked."
        self._out(payload, text)

    # Linking

    def _link(self) -> None:
        client = self._client()
        root = find_project_root() or Path.cwd()
        projects = client.get("projects/")
        wanted = self.ns.project or _project_name(root)
        project = next((p for p in projects if wanted in (p["id"], p["name"])), None)
        if project is None:
            if not self.ns.create and not self._confirm(f"Create the Base project {wanted!r}?"):
                names = ", ".join(p["name"] for p in projects) or "none"
                raise BaseError(f"No Base project {wanted!r} (yours: {names}). Pass --create to make it.")
            project = client.post("projects/", {"name": wanted})
        path = write_link(root, project, client.url)
        self._out({"project": project, "link": str(path)},
                  f"Linked {root} to {project['name']} ({project['id']}). Wrote {path}.")

    def _confirm(self, question: str) -> bool:
        if self.ns.yes:
            return True
        if self.ns.json or not sys.stdin.isatty():
            return False
        return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")

    # Deployments

    def _deploy(self) -> None:
        deployment = self._ensure_deployment(force=self.ns.force, wait=not self.ns.no_wait, message=self.ns.message)
        self._out(deployment, f"Deployment {deployment['id'][:8]} {deployment['status']}: {deployment['url']}")

    def _ensure_deployment(self, force: bool = False, wait: bool = True, message: str | None = None) -> dict:
        """The deployment of the code as it is on disk: an existing one if nothing changed."""
        client = self._client()
        project_id = self._project_id()
        root = find_project_root()
        if root is None:
            raise BaseError("No project here: run from a solarian project directory.")
        files = bundle_files(root)
        digest = bundle_digest(root, files)

        deployment = None
        if not force:
            deployment = next(
                (d for d in client.get(f"projects/{project_id}/deployments/")
                 if d["bundle_sha256"] == digest and d["status"] != "failed"),
                None,
            )
            if deployment is not None and not self.ns.json:
                print(f"No changes since deployment {deployment['id'][:8]}.", file=sys.stderr)
        if deployment is None:
            try:
                payload = write_bundle(root, files)
            except ValueError as exc:
                raise BaseError(str(exc)) from exc
            if not self.ns.json:
                print(f"Uploading {len(files)} files ({len(payload) / 1e6:.1f} MB)...", file=sys.stderr)
            deployment = client.request(
                "POST", f"projects/{project_id}/deployments/", timeout=300,
                files={"bundle": ("bundle.tar.gz", payload, "application/gzip")},
                data={"bundle_sha256": digest, "message": message or _git_subject(root)},
            ).json()
        if wait:
            deployment = self._wait_for_build(client, deployment)
        return deployment

    def _wait_for_build(self, client: BaseClient, deployment: dict) -> dict:
        shown = 0
        while True:
            log = deployment.get("build_log") or ""
            if not self.ns.json and len(log) > shown:
                print(log[shown:], end="" if log.endswith("\n") else "\n", file=sys.stderr)
                shown = len(log)
            if deployment["status"] not in ("queued", "building"):
                break
            time.sleep(2)
            deployment = client.get(f"deployments/{deployment['id']}/")
        if deployment["status"] != "ready":
            raise BaseError(f"Deployment {deployment['id'][:8]} failed: {deployment.get('error_message') or 'see its build log'}")
        return deployment

    def _env(self) -> None:
        client = self._client()
        base = f"projects/{self._project_id()}/env/"
        action = self.ns.env_action
        if action == "ls":
            variables = client.get(base)
            self._out(variables, "\n".join(v["key"] for v in variables) or "No environment variables.")
        elif action == "add":
            value = self.ns.value
            if value is None:
                value = sys.stdin.read().rstrip("\n") if not sys.stdin.isatty() else getpass.getpass(f"{self.ns.key}: ")
            variable = client.post(base, {"key": self.ns.key, "value": value})
            self._out(variable, f"Set {variable['key']}. Jobs started from now on get it.")
        else:
            client.delete(f"{base}{self.ns.key}/")
            self._out({"removed": self.ns.key}, f"Removed {self.ns.key}.")

    # Training

    def _train(self) -> None:
        conf = _conf_from_argv(sys.argv)
        overrides = list(self.ns.overrides)
        config = self.ns.config
        if conf is not None or (config and "=" in config):
            overrides = ([config] if config else []) + overrides
            config = conf
        if not config:
            raise BaseError("Name a training file: `solarian base train umi_pick` or `--conf conf/training/umi_pick`.")
        for pick in self.ns.dataset:
            key, _, dataset_id = pick.partition("=")
            if not key or not dataset_id:
                raise BaseError(f"--dataset takes KEY=ID, got {pick!r}.")
            overrides.append(f"++{key}=base://datasets/{dataset_id}")

        client = self._client()
        project_id = self._project_id()
        body = {
            "config_name": Path(config).name.removesuffix(".yaml"),
            "overrides": overrides,
            "gpu_type": self.ns.gpu_type or "",
            "gpus": self.ns.gpus,
        }
        if not self.ns.no_deploy:
            body["deployment"] = self._ensure_deployment(message=self.ns.message)["id"]
        job = client.post(f"projects/{project_id}/train/", body)
        if self.ns.json or self.ns.no_follow:
            self._out(job, f"Started {job['label']} as run {job['run']}: {job['url']}")
            return

        print(f"Started {job['label']} as run {job['run']}: {job['url']}", file=sys.stderr)
        try:
            job = self._follow_launch(client, job)
            if job["status"] in ("failed", "cancelled"):
                raise BaseError(f"The job {job['status']}: {job.get('error_message') or 'see its launcher log'}")
            self._follow_logs(client, job["run"], tail=200, follow=True)
        except KeyboardInterrupt:
            print(f"\nStopped following; the job keeps running. `solarian base runs logs -f {job['run']}` "
                  "picks it up again.", file=sys.stderr)

    def _follow_launch(self, client: BaseClient, job: dict) -> dict:
        """Print the launcher's output until the job is running on the GPU, or ended."""
        shown = 0
        while True:
            job = client.get(f"train-jobs/{job['id']}/")
            log = job.get("launcher_log") or ""
            if len(log) > shown:
                print(log[shown:], end="" if log.endswith("\n") else "\n", file=sys.stderr)
                shown = len(log)
            if job["status"] not in ("queued", "launching"):
                return job
            time.sleep(2)

    def _follow_logs(self, client: BaseClient, run_id: str, tail: int, follow: bool) -> None:
        page = client.get(f"runs/{run_id}/logs/", params={"limit": tail})
        while True:
            for line in page["lines"]:
                print(line["text"], file=sys.stderr if line["stream"] == "stderr" else sys.stdout)
            sys.stdout.flush()
            if not page["more"]:
                if not follow or page["state"] not in ("queued", "running"):
                    break
                time.sleep(2)
            page = client.get(f"runs/{run_id}/logs/", params={"after": page["last_seq"]})
        if follow:
            print(f"Run {run_id} {page['state']}.", file=sys.stderr)

    def _runs(self) -> None:
        client = self._client()
        action = self.ns.runs_action
        if action == "ls":
            params = {"limit": self.ns.limit}
            if not self.ns.all:
                params["project"] = self._project_id()
            if self.ns.state:
                params["state"] = self.ns.state
            runs = client.get("runs/", params=params)
            rows = [
                f"{r['id']:<10} {r['state']:<9} {_duration(r.get('runtime_s')):>8}  {r['name'] or '—'}"
                for r in runs
            ]
            self._out(runs, "\n".join(rows) or "No runs.")
        elif action == "show":
            run = client.get(f"runs/{self.ns.run_id}/")
            job = run.get("train_job")
            lines = [
                f"{run['name'] or run['id']} ({run['state']}, {_duration(run.get('runtime_s'))})",
                run["url"],
                f"project  {run['project_name']}",
                f"tags     {', '.join(run['tags']) or '—'}",
            ]
            if job:
                lines.append(f"job      {job['label']} on {job['backend']}: {job['status']}")
                lines += [f"ckpt     {job['external'].get('volume')}:{c['path']}" for c in job["checkpoints"][-3:]]
            lines += [f"  {k} = {v}" for k, v in sorted(run["summary"].items()) if not k.startswith("_")]
            self._out(run, "\n".join(lines))
        else:
            if self.ns.json:
                self._out(client.get(f"runs/{self.ns.run_id}/logs/", params={"limit": self.ns.tail}), "")
                return
            try:
                self._follow_logs(client, self.ns.run_id, tail=self.ns.tail, follow=self.ns.follow)
            except KeyboardInterrupt:
                pass

    # Models and endpoints

    def _models(self) -> None:
        client = self._client()
        params = {} if self.ns.all else {"project_id": self._project_id()}
        models = client.get("models/", params=params)
        rows = [
            f"{m['train_job'][:8]}  {m['job_label']:<24} {_size(m['size_bytes']):>9}  {m['path']}"
            + (f"  (serving: {', '.join(e['servable'] for e in m['endpoints'])})" if m["endpoints"] else "")
            for m in models
        ]
        self._out(models, "\n".join(rows) or "No checkpoints yet: train with `solarian base train`.")

    def _endpoints(self) -> None:
        client = self._client()
        action = self.ns.endpoints_action
        if action == "ls":
            params = {} if self.ns.all else {"project_id": self._project_id()}
            if self.ns.kind:
                params["kind"] = self.ns.kind
            if self.ns.status:
                params["status"] = self.ns.status
            endpoints = client.get("endpoints/", params=params)
            self._out(endpoints, "\n".join(_endpoint_row(e) for e in endpoints) or "No endpoints.")
        elif action == "start":
            self._start_endpoint(client)
        elif action == "stop":
            endpoint = client.post(f"endpoints/{self.ns.endpoint_id}/stop/")
            self._out(endpoint, f"Stopping {endpoint['servable']} ({endpoint['url_key']}).")
        else:
            logs = client.get(f"endpoints/{self.ns.endpoint_id}/logs/")
            self._out(logs, logs["text"] or "No logs.")

    def _start_endpoint(self, client: BaseClient) -> None:
        body: dict = {"servable": self.ns.servable, "args": self.ns.server_args}
        if self.ns.checkpoint:
            job, _, path = self.ns.checkpoint.partition(":")
            body["train_job"] = job
            if path:
                body["checkpoint_path"] = path
        for key, value in (("gpu_type", self.ns.gpu_type), ("min_containers", self.ns.min_containers),
                           ("scaledown_s", self.ns.scaledown)):
            if value is not None:
                body[key] = value
        if not self.ns.no_deploy:
            body["deployment"] = self._ensure_deployment(message=self.ns.message)["id"]
        endpoint = client.post(f"projects/{self._project_id()}/endpoints/", body)
        if self.ns.json and self.ns.no_wait:
            self._out(endpoint, "")
            return
        if not self.ns.no_wait:
            endpoint = self._follow_endpoint(client, endpoint)
            if endpoint["status"] == "failed":
                raise BaseError(f"The endpoint failed: {endpoint.get('error_message') or 'see its launcher log'}")
        self._out(endpoint, _endpoint_row(endpoint) + (
            f"\nThe robot's conf/deployment/solarian_base.yaml gets {endpoint['url_key']}: {endpoint['url']}"
            if endpoint.get("url") else ""
        ))

    def _follow_endpoint(self, client: BaseClient, endpoint: dict) -> dict:
        """Print the launcher's output until the endpoint is up, or failed."""
        shown = 0
        while True:
            endpoint = client.get(f"endpoints/{endpoint['id']}/")
            log = endpoint.get("launcher_log") or ""
            if not self.ns.json and len(log) > shown:
                print(log[shown:], end="" if log.endswith("\n") else "\n", file=sys.stderr)
                shown = len(log)
            if endpoint["status"] not in ("queued", "starting"):
                return endpoint
            time.sleep(2)

    # Regions

    def _ping_regions(self) -> None:
        client = self._client()
        regions = [r for r in client.get("regions/") if r["hosts_relays"] and r["probe_host"]]
        if not regions:
            raise BaseError("This Base names no relay regions to measure.")
        results = [
            {"region": r["code"], **_round_trips(r["probe_host"], r["probe_port"], self.ns.count)} for r in regions
        ]
        payload: dict = {"results": results}
        project_id = linked_project_id()
        if project_id and not self.ns.no_report:
            payload = client.post(f"projects/{project_id}/region-latencies/", {
                "source": self.ns.source or socket.gethostname(), "results": results,
            })
            if self.ns.set and payload["suggested_region"]:
                client.patch(f"projects/{project_id}/", {"default_region": payload["suggested_region"]})
                payload["default_region"] = payload["suggested_region"]
        elif self.ns.set:
            raise BaseError("--set needs a linked project to report to. Run `solarian base link`.")

        names = {r["code"]: r["name"] for r in regions}
        lines = [
            f"{r['region']:<26} {names[r['region']]:<20} "
            + (f"{r['rtt_ms']:7.1f} ms" if r["rtt_ms"] is not None else "unreachable")
            + (f"  ({r['lost']} of {r['samples'] + r['lost']} lost)" if r["lost"] else "")
            for r in sorted(results, key=lambda r: (r["rtt_ms"] is None, r["rtt_ms"]))
        ]
        if payload.get("suggested_region"):
            lines.append(f"Suggested for this project, across its sites: {payload['suggested_region']}"
                         + (" (set)" if payload["default_region"] == payload["suggested_region"] else ""))
        self._out(payload, "\n".join(lines))

    def _manifest(self) -> None:
        root = Path(self.ns.root) if self.ns.root else find_project_root() or Path.cwd()
        manifest = build_manifest(root, self.ns.conf_path)
        lines = [f"solarian {manifest['solarian_version']} on Python {manifest['python']}"]
        lines += [f"trainer {t['name']}{' (modal)' if t['modal'] else ''}" for t in manifest["trainers"]]
        lines += [f"config  {c['name']}: trainer {c.get('trainer')}" for c in manifest["train_configs"]]
        lines += [
            f"serve   {s['name']}: {s.get('kind') or '?'} {s.get('service')} -> {s.get('url_key')}"
            + (f" ({s['error']})" if s.get("error") else "")
            for s in manifest["servables"]
        ]
        if manifest["robot"]:
            robot = manifest["robot"]
            lines.append(
                f"robot   {robot['path']}" + (f" at {robot['fps']:g} fps" if "fps" in robot else "")
                + (f" ({robot['error']})" if robot.get("error") else "")
            )
        self._out(manifest, "\n".join(lines))


def _round_trips(host: str, port: int, count: int, timeout_s: float = 2.0) -> dict:
    """The median of ``count`` one-byte echoes off a region's probe, after one to warm the path.

    Echoes on an open connection rather than connects, because a robot's link
    to its relay is a long-lived TCP connection: the handshake is paid once.
    """
    rtts: list[float] = []
    try:
        with socket.create_connection((host, port), timeout=timeout_s) as sock:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            for i in range(count + 1):
                started = time.perf_counter()
                sock.sendall(b"\x00")
                if not sock.recv(1):
                    break
                if i:
                    rtts.append((time.perf_counter() - started) * 1000)
    except OSError:
        pass
    return {
        "rtt_ms": round(statistics.median(rtts), 1) if rtts else None,
        "samples": len(rtts),
        "lost": count - len(rtts),
    }


def _endpoint_row(e: dict) -> str:
    return (f"{e['id'][:8]}  {e['status']:<9} {e['kind']:<8} {e['servable']:<16} "
            f"{e['url_key']:<24} {e.get('url') or '—'}")


def _size(n: int | None) -> str:
    if n is None:
        return "—"
    for unit in ("B", "KB", "MB"):
        if n < 1024:
            return f"{n:.0f}{unit}"
        n /= 1024
    return f"{n:.1f}GB"


def _conf_from_argv(argv: list[str]) -> str | None:
    """``--conf`` as typed: solarian's own parser takes it before this command sees its args."""
    for i, token in enumerate(argv):
        if token == "--conf" and i + 1 < len(argv):
            return argv[i + 1]
        if token.startswith("--conf="):
            return token.split("=", 1)[1]
    return None


def _duration(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m" if hours else f"{minutes}m{secs:02d}s"


def _git_subject(root: Path) -> str:
    """The HEAD commit's subject, to label a deployment; empty outside a git checkout."""
    try:
        return subprocess.run(
            ["git", "log", "-1", "--format=%s"], cwd=root, capture_output=True, text=True, timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _project_name(root: Path) -> str:
    """The pyproject name of the project at ``root``, else the directory name."""
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        match = re.search(r'^name\s*=\s*"([^"]+)"', pyproject.read_text(), re.MULTILINE)
        if match:
            return match.group(1)
    return root.name
