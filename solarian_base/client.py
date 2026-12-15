"""HTTP client for the Solarian Base API, and where its credentials live.

Credentials resolve from the environment first (``SOLARIAN_BASE_URL``,
``SOLARIAN_TOKEN``), which is how a job Base launches is configured, then from
``~/.solarian/auth.json``, which ``solarian base login`` writes. The project a
directory belongs to resolves from ``SOLARIAN_PROJECT_ID``, then from
``.solarian/project.json``, which ``solarian base link`` writes.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

DEFAULT_URL = "http://localhost:8000"
LINK_DIR = ".solarian"
LINK_FILE = "project.json"


class BaseError(RuntimeError):
    """A failed API call, carrying the server's own message."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def home() -> Path:
    return Path(os.environ.get("SOLARIAN_HOME", "~/.solarian")).expanduser()


def auth_file() -> Path:
    return home() / "auth.json"


@dataclass
class Credentials:
    url: str
    token: str | None
    username: str | None = None


def load_credentials() -> Credentials:
    stored: dict[str, Any] = {}
    path = auth_file()
    if path.is_file():
        try:
            stored = json.loads(path.read_text())
        except json.JSONDecodeError:
            stored = {}
    url = os.environ.get("SOLARIAN_BASE_URL") or stored.get("url") or DEFAULT_URL
    token = os.environ.get("SOLARIAN_TOKEN") or stored.get("token")
    return Credentials(url=url.rstrip("/"), token=token, username=stored.get("username"))


def save_credentials(url: str, token: str, username: str) -> Path:
    path = auth_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"url": url.rstrip("/"), "token": token, "username": username}, indent=2))
    path.chmod(0o600)
    return path


def clear_credentials() -> bool:
    path = auth_file()
    if path.is_file():
        path.unlink()
        return True
    return False


def find_project_root(start: Path | None = None) -> Path | None:
    """The nearest directory at or above ``start`` that is linked or is a project."""
    here = (start or Path.cwd()).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / LINK_DIR / LINK_FILE).is_file() or (candidate / "pyproject.toml").is_file():
            return candidate
    return None


def read_link(start: Path | None = None) -> dict[str, Any] | None:
    root = find_project_root(start)
    if root is None:
        return None
    path = root / LINK_DIR / LINK_FILE
    if not path.is_file():
        return None
    return {**json.loads(path.read_text()), "root": str(root)}


def write_link(root: Path, project: dict[str, Any], url: str) -> Path:
    link_dir = root / LINK_DIR
    link_dir.mkdir(exist_ok=True)
    path = link_dir / LINK_FILE
    path.write_text(json.dumps(
        {"projectId": project["id"], "projectName": project["name"], "url": url}, indent=2
    ) + "\n")
    gitignore = root / ".gitignore"
    entry = f"{LINK_DIR}/"
    lines = gitignore.read_text().splitlines() if gitignore.is_file() else []
    if entry not in lines and LINK_DIR not in lines:
        with gitignore.open("a") as f:
            if lines and lines[-1].strip():
                f.write("\n")
            f.write(f"{entry}\n")
    return path


def linked_project_id(start: Path | None = None) -> str | None:
    env = os.environ.get("SOLARIAN_PROJECT_ID")
    if env:
        return env
    link = read_link(start)
    return link["projectId"] if link else None


class BaseClient:
    def __init__(self, url: str | None = None, token: str | None = None, timeout: float = 30.0):
        creds = load_credentials()
        self.url = (url or creds.url).rstrip("/")
        self.token = token if token is not None else creds.token
        self.timeout = timeout
        self.session = requests.Session()

    def require_token(self) -> None:
        if not self.token:
            raise BaseError("Not logged in. Run `solarian base login`, or set SOLARIAN_TOKEN.")

    def request(self, method: str, path: str, *, timeout: float | None = None, **kwargs) -> requests.Response:
        headers = kwargs.pop("headers", {})
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        url = f"{self.url}/api/{path.lstrip('/')}"
        try:
            response = self.session.request(
                method, url, headers=headers, timeout=timeout or self.timeout, **kwargs
            )
        except requests.RequestException as exc:
            raise BaseError(f"Cannot reach Solarian Base at {self.url}: {exc}") from exc
        if response.status_code >= 400:
            raise BaseError(_error_message(response), status=response.status_code)
        return response

    def get(self, path: str, **kwargs) -> Any:
        return _json(self.request("GET", path, **kwargs))

    def post(self, path: str, json: Any = None, **kwargs) -> Any:
        return _json(self.request("POST", path, json=json, **kwargs))

    def patch(self, path: str, json: Any = None, **kwargs) -> Any:
        return _json(self.request("PATCH", path, json=json, **kwargs))

    def delete(self, path: str, **kwargs) -> Any:
        return _json(self.request("DELETE", path, **kwargs))


def _json(response: requests.Response) -> Any:
    return response.json() if response.content else None


def _error_message(response: requests.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return f"HTTP {response.status_code}: {response.text[:300]}"
    if isinstance(body, dict):
        if isinstance(body.get("detail"), str):
            return body["detail"]
        if isinstance(body.get("error"), str):
            return body["error"]
        parts = []
        for key, value in body.items():
            text = " ".join(map(str, value)) if isinstance(value, list) else str(value)
            parts.append(f"{key}: {text}")
        if parts:
            return "; ".join(parts)
    return f"HTTP {response.status_code}"
