"""Evaluation and serving load portable artifacts without trusted resume state."""

import fnmatch
import json
import shutil
from unittest.mock import Mock

import pytest
import torch

from rho.checkpoints import (
    DATA_CONFIG_FILE,
    FEATURES_FILE,
    MANIFEST_FILE,
    POLICY_CONFIG_FILE,
    STATS_FILE,
    TRAINING_STATE_FILE,
    save_state_dict_bundle,
)
from rho.common.types import FeatureType, PolicyFeature
from rho.datasets.lerobot_dataset import LeRobotDatasetConfig
from rho.eval.eval_config import EvalConfig
from rho.policies.rho.configuration_rho import RhoConfig


def _save_training_bundle(tmp_path):
    features = {
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2,)),
        "action": PolicyFeature(type=FeatureType.ACTION, shape=(2,)),
    }
    policy = RhoConfig(feature_dict=features, chunk_size=4, n_action_steps=2, device="cpu")
    dataset = LeRobotDatasetConfig(
        repo_id="example/robot-data",
        root_dir=tmp_path / "original-dataset",
        features=features,
        stats={
            "observation.state": {"mean": [-3.0, 4.0], "std": [1.0, 2.0]},
            "action": {"mean": [10.0, 20.0], "std": [2.0, 3.0]},
        },
    )
    checkpoint = save_state_dict_bundle(
        {"weight": torch.arange(4, dtype=torch.float32).reshape(2, 2)},
        tmp_path / "saved" / "checkpoint_step_0000010",
        step=10,
        policy_config=policy,
        data_config=dataset,
        training_state={"step": 10, "optimizer_state_dict": {}},
    )
    return checkpoint, policy, dataset


@pytest.mark.parametrize("source_kind", ["local", "root", "hub"])
def test_eval_config_loads_metadata_without_training_state(tmp_path, monkeypatch, source_kind):
    checkpoint, saved_policy, saved_dataset = _save_training_bundle(tmp_path)
    metadata = {
        filename: (checkpoint / filename).read_bytes()
        for filename in (MANIFEST_FILE, POLICY_CONFIG_FILE, FEATURES_FILE, DATA_CONFIG_FILE, STATS_FILE)
    }
    snapshot = tmp_path / "cache" / "snapshots" / "revision"

    def filtered_download(**kwargs):
        snapshot.mkdir(parents=True)
        for path in checkpoint.iterdir():
            if any(fnmatch.fnmatch(path.name, pattern) for pattern in kwargs["allow_patterns"]):
                shutil.copyfile(path, snapshot / path.name)
        return str(snapshot)

    download = Mock(side_effect=filtered_download)
    monkeypatch.setattr("rho.checkpoints.snapshot_download", download)
    load_pickle = Mock(side_effect=AssertionError("Inference must not deserialize training state"))
    monkeypatch.setattr(torch, "load", load_pickle)

    if source_kind == "hub":
        source = "example/rho-checkpoint"
        expected_checkpoint = snapshot
    else:
        (checkpoint / TRAINING_STATE_FILE).unlink()
        source = checkpoint if source_kind == "local" else checkpoint.parent
        expected_checkpoint = checkpoint

    config = EvalConfig(
        pretrained_checkpoint=str(source),
        checkpoint_revision="revision",
        checkpoint_cache_dir=str(tmp_path / "cache"),
        execution_horizon=1,
        device="cpu",
    )

    assert config.pretrained_checkpoint == expected_checkpoint
    assert isinstance(config.policy, RhoConfig)
    assert config.policy.feature_dict == saved_policy.feature_dict
    assert config.policy.chunk_size == 4
    assert config.policy.n_action_steps == 2
    assert isinstance(config.dataset, LeRobotDatasetConfig)
    assert config.dataset.repo_id == saved_dataset.repo_id
    assert config.dataset.root_dir is None
    assert config.dataset.features == saved_dataset.features
    assert config.dataset.chunk_size == 4
    for key, stats in saved_dataset.stats.items():
        for statistic, values in stats.items():
            torch.testing.assert_close(
                torch.as_tensor(config.dataset.stats[key][statistic]),
                torch.as_tensor(values),
                check_dtype=False,
            )
    assert config.policy_interface_cfg.data_config is config.dataset
    assert config.policy_interface_cfg.execution_horizon == 1
    assert not (expected_checkpoint / TRAINING_STATE_FILE).exists()
    manifest = json.loads((expected_checkpoint / MANIFEST_FILE).read_text())
    assert manifest["artifacts"]["training_state"] == TRAINING_STATE_FILE
    for filename, contents in metadata.items():
        assert (checkpoint / filename).read_bytes() == contents
        assert (expected_checkpoint / filename).read_bytes() == contents
    load_pickle.assert_not_called()
    if source_kind == "hub":
        download.assert_called_once()
        assert download.call_args.kwargs["repo_id"] == source
        assert download.call_args.kwargs["revision"] == "revision"
        assert download.call_args.kwargs["cache_dir"] == str(tmp_path / "cache")
        assert TRAINING_STATE_FILE not in download.call_args.kwargs["allow_patterns"]
    else:
        download.assert_not_called()


def test_eval_config_does_not_read_cached_training_state(tmp_path, monkeypatch):
    checkpoint, _, _ = _save_training_bundle(tmp_path)
    training_state = checkpoint / TRAINING_STATE_FILE
    training_state.write_bytes(b"not a pickle")
    load_pickle = Mock(side_effect=AssertionError("Inference must not deserialize training state"))
    monkeypatch.setattr(torch, "load", load_pickle)

    config = EvalConfig(pretrained_checkpoint=str(checkpoint), device="cpu")

    assert config.pretrained_checkpoint == checkpoint
    assert training_state.read_bytes() == b"not a pickle"
    load_pickle.assert_not_called()


@pytest.mark.parametrize(
    "missing_file", [POLICY_CONFIG_FILE, FEATURES_FILE, DATA_CONFIG_FILE, STATS_FILE, "model.safetensors"]
)
def test_eval_config_still_requires_declared_portable_artifacts(tmp_path, missing_file):
    checkpoint, _, _ = _save_training_bundle(tmp_path)
    (checkpoint / TRAINING_STATE_FILE).unlink()
    (checkpoint / missing_file).unlink()

    with pytest.raises(FileNotFoundError) as error:
        EvalConfig(pretrained_checkpoint=str(checkpoint), device="cpu")

    expected = "No safetensors model weights found" if missing_file == "model.safetensors" else missing_file
    assert expected in str(error.value)
