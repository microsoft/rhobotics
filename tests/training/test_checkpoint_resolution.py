import fnmatch
import shutil
from unittest.mock import patch

import pytest
import torch
from torch import nn

from rho.checkpoints import (
    MANIFEST_FILE,
    TRAINING_STATE_FILE,
    list_completed_checkpoints,
    load_bundle_state_dict,
    resolve_checkpoint,
    resolve_latest_checkpoint,
    save_checkpoint_bundle,
    validate_checkpoint,
)


def _save_bundle(path, step=10):
    policy = nn.Linear(2, 2)
    save_checkpoint_bundle(policy, path, step=step, training_state={"step": step})
    return policy


@pytest.mark.parametrize("include_training_state", [False, True])
def test_hub_resolution_validates_only_requested_artifacts(tmp_path, include_training_state):
    source = tmp_path / "source"
    policy = _save_bundle(source)
    snapshot = tmp_path / "snapshot"
    manifest = (source / MANIFEST_FILE).read_bytes()

    def filtered_download(**kwargs):
        snapshot.mkdir()
        for path in source.iterdir():
            if any(fnmatch.fnmatch(path.name, pattern) for pattern in kwargs["allow_patterns"]):
                shutil.copy2(path, snapshot / path.name)
        return str(snapshot)

    with (
        patch("rho.checkpoints.snapshot_download", side_effect=filtered_download) as download,
        patch("torch.load", side_effect=AssertionError("resolution must not deserialize training state")),
    ):
        resolved = resolve_checkpoint(
            "example/training-bundle",
            revision="test-revision",
            cache_dir=tmp_path / "cache",
            include_training_state=include_training_state,
        )
        restored = load_bundle_state_dict(resolved)

    assert resolved == snapshot
    assert download.call_args.kwargs["repo_id"] == "example/training-bundle"
    assert download.call_args.kwargs["revision"] == "test-revision"
    assert download.call_args.kwargs["cache_dir"] == str(tmp_path / "cache")
    assert (TRAINING_STATE_FILE in download.call_args.kwargs["allow_patterns"]) == include_training_state
    assert (snapshot / TRAINING_STATE_FILE).exists() == include_training_state
    assert (source / TRAINING_STATE_FILE).is_file()
    assert (source / MANIFEST_FILE).read_bytes() == manifest
    assert (snapshot / MANIFEST_FILE).read_bytes() == manifest
    for key, expected in policy.state_dict().items():
        torch.testing.assert_close(restored[key], expected)


def test_hub_resume_resolution_rejects_missing_declared_state(tmp_path):
    snapshot = tmp_path / "snapshot"
    _save_bundle(snapshot)
    (snapshot / TRAINING_STATE_FILE).unlink()

    with (
        patch("rho.checkpoints.snapshot_download", return_value=str(snapshot)),
        pytest.raises(FileNotFoundError, match=TRAINING_STATE_FILE),
    ):
        resolve_checkpoint("example/incomplete-training-bundle", include_training_state=True)


def test_local_resolution_preserves_strict_discovery_defaults(tmp_path):
    bundle = tmp_path / "bundle"
    _save_bundle(bundle)
    (bundle / TRAINING_STATE_FILE).unlink()

    with patch("rho.checkpoints.snapshot_download") as download:
        assert resolve_checkpoint(bundle) == bundle
        with pytest.raises(FileNotFoundError, match=TRAINING_STATE_FILE):
            resolve_checkpoint(bundle, include_training_state=True)
    download.assert_not_called()

    validate_checkpoint(bundle, validate_training_state=False)
    assert list_completed_checkpoints(bundle, validate_training_state=False) == [bundle]
    assert resolve_latest_checkpoint(bundle, validate_training_state=False) == bundle
    for discover in (validate_checkpoint, list_completed_checkpoints, resolve_latest_checkpoint):
        with pytest.raises(FileNotFoundError, match=TRAINING_STATE_FILE):
            discover(bundle)


def test_numbered_discovery_selects_latest_usable_bundle_for_each_mode(tmp_path):
    complete = tmp_path / "checkpoint_step_0000010"
    portable = tmp_path / "checkpoint_step_0000020"
    corrupt = tmp_path / "checkpoint_step_0000030"
    for step, path in ((10, complete), (20, portable), (30, corrupt)):
        _save_bundle(path, step)
    (portable / TRAINING_STATE_FILE).unlink()
    next(corrupt.glob("*.safetensors")).write_bytes(b"")

    assert list_completed_checkpoints(tmp_path) == [complete]
    assert list_completed_checkpoints(tmp_path, validate_training_state=False) == [complete, portable]
    assert resolve_latest_checkpoint(tmp_path) == complete
    assert resolve_latest_checkpoint(tmp_path, validate_training_state=False) == portable
    assert resolve_checkpoint(tmp_path) == portable
    assert resolve_checkpoint(tmp_path, include_training_state=True) == complete


@pytest.mark.parametrize("validate_training_state", [False, True])
def test_discovery_preserves_legacy_files_and_bundle_preference(tmp_path, validate_training_state):
    legacy = tmp_path / "checkpoint_step_0000010.pt"
    torch.save({"step": 10}, legacy)
    bundle = legacy.with_suffix("")
    _save_bundle(bundle)
    (bundle / TRAINING_STATE_FILE).unlink()
    expected = legacy if validate_training_state else bundle

    assert list_completed_checkpoints(tmp_path, validate_training_state=validate_training_state) == [expected]
    assert resolve_latest_checkpoint(tmp_path, validate_training_state=validate_training_state) == expected
    assert resolve_checkpoint(legacy, include_training_state=validate_training_state) == legacy


@pytest.mark.parametrize("validate_training_state", [False, True])
def test_discovery_preserves_legacy_latest_fallback(tmp_path, validate_training_state):
    latest = tmp_path / "checkpoint_latest.pt"
    torch.save({"step": 10}, latest)

    assert resolve_latest_checkpoint(tmp_path, validate_training_state=validate_training_state) == latest
