import json
from unittest.mock import patch

import pytest
import torch
from torch import nn

from rho.checkpoints import (
    FEATURES_FILE,
    MANIFEST_FILE,
    POLICY_CONFIG_FILE,
    TRAINING_STATE_FILE,
    WEIGHTS_INDEX_FILE,
    load_bundle_state_dict,
    load_bundle_weights,
    save_state_dict_bundle,
    validate_checkpoint_bundle,
)


@pytest.fixture
def saved_bundle(tmp_path):
    state_dict = {
        "weight": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        "bias": torch.tensor([5.0, 6.0]),
    }
    checkpoint = tmp_path / "checkpoint_step_0000010"
    save_state_dict_bundle(
        state_dict,
        checkpoint,
        step=10,
        policy_config={
            "name": "tiny",
            "feature_dict": {"observation.state": {"shape": [2], "type": "STATE"}},
        },
        training_state={"step": 10},
        max_shard_size=8,
    )
    return checkpoint, state_dict


def _replace_training_state(checkpoint, contents):
    path = checkpoint / TRAINING_STATE_FILE
    if contents is None:
        path.unlink()
    else:
        path.write_bytes(contents)


@pytest.mark.parametrize(
    "contents", [None, b"", b"not a torch checkpoint"], ids=["missing", "empty", "invalid"]
)
def test_weight_loaders_ignore_training_state(saved_bundle, contents):
    checkpoint, expected = saved_bundle
    _replace_training_state(checkpoint, contents)
    manifest_before = (checkpoint / MANIFEST_FILE).read_bytes()
    model = nn.Linear(2, 2)

    with patch("rho.checkpoints.torch.load", side_effect=AssertionError("Training state must not be loaded")):
        state_dict = load_bundle_state_dict(checkpoint)
        load_bundle_weights(model, checkpoint)
        manifest = validate_checkpoint_bundle(checkpoint, validate_training_state=False)

    assert manifest["artifacts"]["training_state"] == TRAINING_STATE_FILE
    assert (checkpoint / MANIFEST_FILE).read_bytes() == manifest_before
    assert state_dict.keys() == expected.keys()
    for key, tensor in expected.items():
        assert torch.equal(state_dict[key], tensor)
        assert torch.equal(model.state_dict()[key], tensor)


@pytest.mark.parametrize(
    ("contents", "error"),
    [(None, FileNotFoundError), (b"", ValueError)],
    ids=["missing", "empty"],
)
def test_default_validation_requires_declared_training_state(saved_bundle, contents, error):
    checkpoint, _ = saved_bundle
    _replace_training_state(checkpoint, contents)

    with pytest.raises(error, match=TRAINING_STATE_FILE):
        validate_checkpoint_bundle(checkpoint)


@pytest.mark.parametrize(
    ("artifact", "contents", "error"),
    [
        (POLICY_CONFIG_FILE, None, FileNotFoundError),
        (FEATURES_FILE, b"", ValueError),
        ("weight_shard", None, FileNotFoundError),
        ("weight_shard", b"", ValueError),
        (WEIGHTS_INDEX_FILE, b'{"weight_map": {}}', ValueError),
    ],
    ids=["missing-policy", "empty-features", "missing-shard", "empty-shard", "invalid-index"],
)
def test_portable_validation_rejects_incomplete_model_artifacts(saved_bundle, artifact, contents, error):
    checkpoint, _ = saved_bundle
    _replace_training_state(checkpoint, None)
    if artifact == "weight_shard":
        index = json.loads((checkpoint / WEIGHTS_INDEX_FILE).read_text())
        artifact = index["weight_map"]["weight"]
    path = checkpoint / artifact
    if contents is None:
        path.unlink()
    else:
        path.write_bytes(contents)

    with pytest.raises(error):
        validate_checkpoint_bundle(checkpoint, validate_training_state=False)


def test_portable_validation_checks_training_state_artifact_name(saved_bundle):
    checkpoint, _ = saved_bundle
    manifest_path = checkpoint / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text())
    manifest["artifacts"]["training_state"] = []
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="invalid artifact name"):
        validate_checkpoint_bundle(checkpoint, validate_training_state=False)
