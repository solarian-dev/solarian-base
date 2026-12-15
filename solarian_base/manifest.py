"""What a deployment contains, as Base needs to know it without importing the project.

Base runs ``solarian base manifest --json`` inside every deployment it builds
and stores the result: the trainers installed (with each one's config JSON
Schema, which the GUI renders as a form), the project's training files,
``conf/training/*.yaml`` (with the keys that name local files, which the GUI
offers dataset pickers for), the services installed, the project confs
Base can serve: those with a ``server:`` block, and the project's robot.
"""

from __future__ import annotations

import importlib.metadata
import logging
import platform
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: Keys that look like paths but are written by the run, never read: its
#: outputs, and scratch such as the UMI dataset's decode cache.
OUTPUT_KEYS = frozenset({"output_dir", "cache_dir"})


def looks_like_path(value: Any) -> bool:
    """The rule ``solarian modal-train`` uses to decide what to upload."""
    return isinstance(value, str) and "://" not in value and ("/" in value or value.startswith("~"))


def _schema_node(node: dict, defs: dict) -> dict:
    """``node`` with an ``Optional`` unwrapped and a ``$ref`` followed."""
    options = [option for option in node.get("anyOf", [node]) if option.get("type") != "null"]
    node = options[0] if options else {}
    ref = node.get("$ref")
    return defs[ref.rsplit("/", 1)[1]] if ref else node


def schema_field(schema: dict, key: str) -> dict:
    """The JSON Schema property at the dotted ``key``; ``{}`` where the schema does not type it."""
    defs = schema.get("$defs", {})
    node = schema
    for part in key.split("."):
        node = _schema_node(node, defs)
        node = node.get("items", {}) if part.isdigit() else node.get("properties", {}).get(part, {})
    return node


def _is_path(value: Any) -> bool:
    # An interpolation is derived from other keys, which are listed themselves.
    return looks_like_path(value) and "${" not in value


def path_keys(cfg: Any, prefix: str = "", list_key: str | None = None) -> list[dict[str, Any]]:
    """Every path-like value, keyed as a Hydra override would address it.

    Each item carries ``siblings``, the plain scalars beside it, which is what
    a new entry of its list repeats (a mix entry's ``weight``) and what
    qualifies it (a validation path's ``val_ratio``). An item inside a list
    of mappings names that list (``list``) and its own field (``field``), so
    the list can be rewritten whole with any number of entries.
    """
    found: list[dict[str, Any]] = []
    if isinstance(cfg, dict):
        items = [(str(k), v) for k, v in cfg.items() if k not in OUTPUT_KEYS]
    elif isinstance(cfg, list):
        items = [(str(i), v) for i, v in enumerate(cfg)]
    else:
        return found
    siblings = {
        key: value for key, value in items
        if (value is None or isinstance(value, (bool, int, float, str)))
        and not _is_path(value) and not (isinstance(value, str) and "${" in value)
    }
    for key, value in items:
        name = f"{prefix}.{key}" if prefix else key
        if _is_path(value):
            item: dict[str, Any] = {"key": name, "value": value, "siblings": siblings}
            if list_key is not None:
                item.update({"list": list_key, "field": key})
            found.append(item)
        else:
            found.extend(path_keys(value, name, prefix if isinstance(cfg, list) else None))
    return found


#: Suffixes of the weights files trainers write and read.
CHECKPOINT_SUFFIXES = (".ckpt", ".pt", ".pth", ".safetensors")


def path_kind(key: str, value: str) -> str:
    """``checkpoint`` for weights to start from, which Base fills from its models; else ``dataset``."""
    leaf = key.rsplit(".", 1)[-1]
    return "checkpoint" if re.search(r"ckpt|checkpoint", leaf) or value.endswith(CHECKPOINT_SUFFIXES) else "dataset"


def _description(path: Path) -> str:
    """The comment block a config file opens with."""
    lines = []
    for line in path.read_text().splitlines():
        if not line.startswith("#"):
            break
        lines.append(line.lstrip("#").strip())
    return "\n".join(lines).strip()


def _load(conf_dir: Path, name: str) -> dict:
    """``conf/training/<name>.yaml`` composed as ``solarian train`` composes it."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    with initialize_config_dir(version_base=None, config_dir=str(conf_dir / "training"), job_name="solarian_manifest"):
        cfg = compose(config_name=name, overrides=[f"hydra.searchpath=['file://{conf_dir}']"])
        return OmegaConf.to_container(cfg, resolve=False)


def train_configs(root: Path, conf_path: str = "conf") -> list[dict[str, Any]]:
    conf_dir = (root / conf_path).resolve()
    if not (conf_dir / "training").is_dir():
        return []
    from solarian.core.ai.system1.trainer_registry import discover_trainer_classes

    trainer_classes = discover_trainer_classes()
    out = []
    for path in sorted((conf_dir / "training").glob("*.yaml")):
        entry: dict[str, Any] = {"name": path.stem, "path": f"{conf_path}/training/{path.name}", "description": _description(path)}
        try:
            cfg = _load(conf_dir, path.stem)
        except Exception as exc:  # noqa: BLE001 - one broken config must not hide the others
            entry["error"] = str(exc).splitlines()[0]
            out.append(entry)
            continue
        logging_cfg = cfg.get("logging") if isinstance(cfg.get("logging"), dict) else {}
        logger_cfg = cfg.get("logger") if isinstance(cfg.get("logger"), dict) else {}
        # A trainer this environment lacks leaves its keys untyped: listed, never nullable.
        trainer_cls = trainer_classes.get(cfg.get("trainer"))
        schema = trainer_cls.config_class().model_json_schema() if trainer_cls else {}
        keys = path_keys(cfg)
        for item in keys:
            field = schema_field(schema, item["key"])
            item["nullable"] = any(option.get("type") == "null" for option in field.get("anyOf", []))
            item["description"] = field.get("description", "")
            item["kind"] = path_kind(item["key"], item["value"])
            # Relative to the deployment root, as the launch resolves it; a path elsewhere
            # on the build machine counts only under the local runtime, which shares it.
            item["exists"] = (root / Path(item["value"]).expanduser()).exists()
        entry.update({
            "trainer": cfg.get("trainer"),
            "job_name": cfg.get("job_name"),
            "modal": cfg.get("modal"),
            "logging_backend": logging_cfg.get("backend") or logger_cfg.get("type"),
            "path_keys": keys,
        })
        out.append(entry)
    return out


def trainers() -> list[dict[str, Any]]:
    from solarian.core.ai.system1.policy_trainer import PolicyTrainer
    from solarian.core.ai.system1.trainer_registry import discover_trainer_classes

    out = []
    for name, cls in sorted(discover_trainer_classes().items()):
        entry: dict[str, Any] = {"name": name, "class": f"{cls.__module__}:{cls.__qualname__}", "doc": (cls.__doc__ or "").strip()}
        try:
            entry["schema"] = cls.config_class().model_json_schema()
        except Exception as exc:  # noqa: BLE001 - a schema that will not render is reported, not fatal
            entry["schema"] = None
            entry["error"] = str(exc)
        entry["modal"] = cls.modal_spec.__func__ is not PolicyTrainer.modal_spec.__func__
        if entry["modal"]:
            entry["python_version"] = cls.modal_spec().python_version
        out.append(entry)
    return out


#: The keys a conf names its server's URL with: a processor's, a skill's.
URL_KEYS = ("server_url", "policy_server_url")
_DEPLOYMENT_REF = re.compile(r"^\$\{(?:oc\.select:)?deployment\.([A-Za-z0-9_]+)(?:,[^}]*)?\}$")


def deployment_key(value: Any) -> str | None:
    """``X`` when ``value`` is exactly ``${deployment.X}`` or ``${oc.select:deployment.X,...}``."""
    match = _DEPLOYMENT_REF.match(value) if isinstance(value, str) else None
    return match.group(1) if match else None


def services() -> list[dict[str, Any]]:
    from solarian.services.service import Service, discover_services

    return [
        {
            "name": name,
            "server_module": cls.server_module,
            "default_port": cls.default_port,
            "takes_checkpoint": cls.checkpoint_arg is not None,
            "modal": cls.modal_spec.__func__ is not Service.modal_spec.__func__,
        }
        for name, cls in sorted(discover_services().items())
    ]


def servables(root: Path, conf_path: str = "conf", installed: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """The confs under ``conf/services/`` and ``conf/skills/`` with a ``server:`` block.

    ``url_key`` is the deployment key the conf reads its server's URL from:
    the key a hosted endpoint's URL is written to in the robot's connection
    file, so the conf reaches it unchanged.
    """
    from solarian.services.launch import SERVER_KEY, read_conf

    by_name = {s["name"]: s for s in (services() if installed is None else installed)}
    out = []
    for folder in ("services", "skills"):
        for path in sorted((root / conf_path / folder).glob("*.yaml")):
            entry: dict[str, Any] = {"name": path.stem, "path": f"{conf_path}/{folder}/{path.name}", "folder": folder}
            try:
                raw = read_conf(path)
            except Exception as exc:  # noqa: BLE001 - one broken conf must not hide the others
                entry["error"] = str(exc).splitlines()[0]
                out.append(entry)
                continue
            if not isinstance(raw, dict) or not isinstance(raw.get(SERVER_KEY), dict):
                continue
            block = raw[SERVER_KEY]
            service = block.get("service")
            url_key = next((k for k in map(deployment_key, (raw.get(key) for key in URL_KEYS)) if k), None)
            entry.update({
                "description": _description(path),
                "service": service,
                "url_key": url_key,
                "checkpoint_key": deployment_key(block.get("checkpoint")),
                "args": [str(a) for a in block.get("args") or []],
            })
            installed_service = by_name.get(service)
            if not service:
                entry["error"] = "server.service is not set"
            elif installed_service is None:
                entry["error"] = f"service {service!r} is not installed"
            else:
                # A literal checkpoint (TAPNext's published tapnextpp_512.ckpt) is
                # the service's own weights; only one the deployment names is a
                # policy Base serves from its training jobs.
                is_policy = installed_service["takes_checkpoint"] and entry["checkpoint_key"] is not None
                entry["kind"] = "policy" if is_policy else "service"
            if url_key is None and "error" not in entry:
                entry["error"] = (
                    f"no {' or '.join(URL_KEYS)}: ${{deployment.<key>}} to point at a hosted endpoint"
                )
            out.append(entry)
    return out


def robot(root: Path, conf_path: str = "conf") -> dict[str, Any] | None:
    """The project's robot, ``conf/robot.yaml``; None for a project without one.

    Base keeps one robot per project that has it, so a deployment is what
    registers the robot a connection file is downloaded for.
    """
    from solarian.services.launch import read_conf

    path = root / conf_path / "robot.yaml"
    if not path.is_file():
        return None
    entry: dict[str, Any] = {"path": f"{conf_path}/robot.yaml", "description": _description(path)}
    try:
        raw = read_conf(path)
    except Exception as exc:  # noqa: BLE001 - reported in the manifest, not fatal to the deployment
        entry["error"] = str(exc).splitlines()[0]
        return entry
    fps = raw.get("fps") if isinstance(raw, dict) else None
    # An interpolated fps is resolved per host, so Base keeps its own default.
    if isinstance(fps, (int, float)) and not isinstance(fps, bool):
        entry["fps"] = float(fps)
    return entry


def plugins() -> list[dict[str, str]]:
    """Installed distributions that plug into solarian, by any entry-point group."""
    found = {}
    for dist in importlib.metadata.distributions():
        if any(ep.group.startswith("solarian.") for ep in dist.entry_points):
            found[dist.metadata["Name"]] = dist.version
    return [{"name": name, "version": found[name]} for name in sorted(found)]


def deployments(root: Path, conf_path: str = "conf") -> list[str]:
    """The project's deployment profiles, so Base can pick the one its relays and controllers extend.

    Base's own generated profiles (``sb-*`` and the robot's ``solarian_base``) are left out.
    """
    directory = root / conf_path / "deployment"
    return sorted(
        path.stem for path in directory.glob("*.yaml")
        if not path.stem.startswith("sb-") and path.stem != "solarian_base"
    )


def build_manifest(root: Path, conf_path: str = "conf") -> dict[str, Any]:
    try:
        solarian_version = importlib.metadata.version("solarian")
    except importlib.metadata.PackageNotFoundError:
        solarian_version = None
    installed = services()
    return {
        "schema_version": 1,
        "solarian_version": solarian_version,
        "python": platform.python_version(),
        "plugins": plugins(),
        "trainers": trainers(),
        "train_configs": train_configs(root, conf_path),
        "services": installed,
        "servables": servables(root, conf_path, installed),
        "robot": robot(root, conf_path),
        "deployments": deployments(root, conf_path),
    }
