from typing import List, Optional

from pydantic import BaseModel, Field

from solarian_base.manifest import deployment_key, deployments, robot, schema_field, servables, train_configs

TRAINING = """\
# Pick on the side episodes.
#
#   solarian train --conf conf/training/pick

trainer: umi
job_name: pick
output_dir: /mnt/out/pick
modal: null

task:
  dataset_path: ${task.dataset_mix[0].path}
  dataset_mix:
    - path: /mnt/data/side.zarr.zip
      weight: 1.0
  dataset:
    val_ratio: 0.05
    val_dataset_path: ~/val.zarr.zip
    cache_dir: /tmp/solarian_umi_cache
training:
  resume: false
  init_from_ckpt: weights/init.ckpt
logging:
  backend: wandb
multi_run:
  run_dir: data/outputs/${now:%Y.%m.%d}/${name}
"""


class Entry(BaseModel):
    path: str


class Dataset(BaseModel):
    val_dataset_path: Optional[str] = Field(description="Validated on in full.")


class Task(BaseModel):
    dataset_mix: List[Entry]
    dataset: Dataset


class PickConfig(BaseModel):
    task: Task
    init: Optional[Task]


class PickTrainer:
    @staticmethod
    def config_class():
        return PickConfig


def _write(tmp_path):
    (tmp_path / "conf" / "training").mkdir(parents=True)
    (tmp_path / "conf" / "training" / "pick.yaml").write_text(TRAINING)
    (tmp_path / "conf" / "train-old.yaml").write_text("trainer: umi\njob_name: old\n")
    (tmp_path / "weights").mkdir()
    (tmp_path / "weights" / "init.ckpt").write_bytes(b"w")


def test_training_files_are_listed_with_their_path_keys(tmp_path, monkeypatch):
    monkeypatch.setattr("solarian.core.ai.system1.trainer_registry.discover_trainer_classes",
                        lambda: {"umi": PickTrainer})
    _write(tmp_path)

    [entry] = train_configs(tmp_path)

    assert entry["name"] == "pick"
    assert entry["path"] == "conf/training/pick.yaml"
    assert entry["description"].startswith("Pick on the side episodes.")
    assert entry["trainer"] == "umi"
    assert entry["job_name"] == "pick"
    assert entry["logging_backend"] == "wandb"
    assert entry["path_keys"] == [
        {"key": "task.dataset_mix.0.path", "value": "/mnt/data/side.zarr.zip", "siblings": {"weight": 1.0},
         "list": "task.dataset_mix", "field": "path",
         "nullable": False, "description": "", "kind": "dataset", "exists": False},
        {"key": "task.dataset.val_dataset_path", "value": "~/val.zarr.zip", "siblings": {"val_ratio": 0.05},
         "nullable": True, "description": "Validated on in full.", "kind": "dataset", "exists": False},
        {"key": "training.init_from_ckpt", "value": "weights/init.ckpt", "siblings": {"resume": False},
         "nullable": False, "description": "", "kind": "checkpoint", "exists": True},
    ]


def test_a_trainer_missing_here_leaves_its_path_keys_untyped(tmp_path, monkeypatch):
    monkeypatch.setattr("solarian.core.ai.system1.trainer_registry.discover_trainer_classes", dict)
    _write(tmp_path)

    [entry] = train_configs(tmp_path)

    assert [item["nullable"] for item in entry["path_keys"]] == [False, False, False]


def test_schema_field_follows_refs_lists_and_optionals():
    schema = PickConfig.model_json_schema()

    assert schema_field(schema, "task.dataset_mix.0.path")["type"] == "string"
    assert schema_field(schema, "init.dataset.val_dataset_path")["description"] == "Validated on in full."
    assert schema_field(schema, "task.untyped.key") == {}


def test_a_project_without_training_files_lists_none(tmp_path):
    (tmp_path / "conf").mkdir()

    assert train_configs(tmp_path) == []


INSTALLED = [
    {"name": "sam2-tracker", "takes_checkpoint": False},
    {"name": "diffusion-policy", "takes_checkpoint": True},
]


def test_confs_with_a_server_block_are_servable(tmp_path):
    services_dir = tmp_path / "conf" / "services"
    skills_dir = tmp_path / "conf" / "skills"
    services_dir.mkdir(parents=True)
    skills_dir.mkdir(parents=True)
    (services_dir / "bbox_tracker.yaml").write_text(
        "# SAM 2 tracker.\nserver_url: ${deployment.bbox_tracker_url}\n"
        "server:\n  service: sam2-tracker\n  args: [--model, small]\n"
    )
    (services_dir / "plain.yaml").write_text("server_url: http://localhost:1\n")
    (skills_dir / "umi_pnp.yaml").write_text(
        "policy_server_url: ${deployment.pnp_policy_server_url}\n"
        "server:\n  service: diffusion-policy\n  checkpoint: ${oc.select:deployment.pnp_policy_checkpoint,null}\n"
    )
    (skills_dir / "local.yaml").write_text(
        "policy_server_url: http://localhost:8001\nserver:\n  service: diffusion-policy\n"
    )
    (skills_dir / "gone.yaml").write_text(
        "policy_server_url: ${deployment.x}\nserver:\n  service: lerobot-act\n"
    )
    (services_dir / "point_tracker.yaml").write_text(
        "server_url: ${deployment.tapnext_url}\nserver:\n  service: tapnext\n  checkpoint: tapnextpp_512.ckpt\n"
    )

    found = {s["name"]: s for s in servables(tmp_path, installed=[*INSTALLED, {"name": "tapnext", "takes_checkpoint": True}])}

    assert set(found) == {"bbox_tracker", "umi_pnp", "local", "gone", "point_tracker"}, "plain has no server block"
    points = found["point_tracker"]
    assert (points["kind"], points["url_key"], points["checkpoint_key"]) == ("service", "tapnext_url", None), (
        "a conf's own published weights are no training job's checkpoint")
    tracker = found["bbox_tracker"]
    assert (tracker["kind"], tracker["url_key"], tracker["path"]) == (
        "service", "bbox_tracker_url", "conf/services/bbox_tracker.yaml")
    assert tracker["args"] == ["--model", "small"] and tracker["description"] == "SAM 2 tracker."
    policy = found["umi_pnp"]
    assert (policy["kind"], policy["url_key"], policy["checkpoint_key"]) == (
        "policy", "pnp_policy_server_url", "pnp_policy_checkpoint")
    assert "error" not in tracker and "error" not in policy
    assert "policy_server_url" in found["local"]["error"], "a literal URL cannot point at Base"
    assert "not installed" in found["gone"]["error"]


def test_deployment_key():
    assert deployment_key("${deployment.bbox_tracker_url}") == "bbox_tracker_url"
    assert deployment_key("${oc.select:deployment.ckpt,null}") == "ckpt"
    assert deployment_key("http://${deployment.host}:8001") is None
    assert deployment_key(None) is None


def test_the_robot_conf_is_the_projects_robot(tmp_path):
    conf = tmp_path / "conf"
    conf.mkdir()
    assert robot(tmp_path) is None

    (conf / "robot.yaml").write_text("# Solarian Arm 1.\nconnection: ${deployment.connection}\nfps: 30\n")
    assert robot(tmp_path) == {"path": "conf/robot.yaml", "description": "Solarian Arm 1.", "fps": 30.0}

    (conf / "robot.yaml").write_text("fps: ${deployment.fps}\n")
    assert "fps" not in robot(tmp_path), "an interpolated fps is resolved per host"


def test_deployment_profiles_leave_out_the_ones_base_generates(tmp_path):
    assert deployments(tmp_path) == []
    directory = tmp_path / "conf" / "deployment"
    directory.mkdir(parents=True)
    for name in ("default", "lab", "sb-relay-1a2b", "solarian_base"):
        (directory / f"{name}.yaml").write_text("{}\n")
    assert deployments(tmp_path) == ["default", "lab"]
