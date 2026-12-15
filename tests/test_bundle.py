"""What ``solarian base deploy`` uploads."""

import io
import tarfile

import pytest

from solarian_base import bundle


@pytest.fixture
def project(tmp_path):
    files = {
        "pyproject.toml": "[project]\nname='arm1'\n",
        "conf/training/pick.yaml": "trainer: diffusion\n",
        "arm1/__init__.py": "",
        "data/episode_0.zarr": "x" * 100,
        "outputs/ckpt.pt": "w",
        "arm1/__pycache__/x.pyc": "",
        ".solarian/project.json": "{}",
        "secrets.env": "TOKEN=1",
        "notes/big.bin": "b",
    }
    for rel, text in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    (tmp_path / ".gitignore").write_text("*.env\n")
    (tmp_path / ".solarianignore").write_text("notes/\n")
    return tmp_path


def test_data_outputs_and_ignored_files_stay_behind(project):
    assert bundle.bundle_files(project) == [
        ".gitignore", ".solarianignore", "arm1/__init__.py", "conf/training/pick.yaml", "pyproject.toml",
    ]


def test_the_bundle_is_reproducible_and_holds_the_files(project):
    files = bundle.bundle_files(project)

    first = bundle.write_bundle(project, files)
    assert bundle.write_bundle(project, files) == first
    with tarfile.open(fileobj=io.BytesIO(first), mode="r:gz") as archive:
        assert archive.getnames() == files
        assert archive.extractfile("conf/training/pick.yaml").read() == b"trainer: diffusion\n"


def test_the_digest_follows_contents_not_timestamps(project):
    files = bundle.bundle_files(project)
    before = bundle.bundle_digest(project, files)

    (project / "pyproject.toml").touch()
    assert bundle.bundle_digest(project, files) == before

    (project / "conf/training/pick.yaml").write_text("trainer: act\n")
    assert bundle.bundle_digest(project, files) != before


def test_an_oversized_bundle_names_its_largest_files(project, monkeypatch):
    monkeypatch.setattr(bundle, "MAX_BUNDLE_BYTES", 10)

    with pytest.raises(ValueError, match="pyproject.toml"):
        bundle.write_bundle(project, bundle.bundle_files(project))
