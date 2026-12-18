"""Tests for the `model` config section with a name."""

from pathlib import Path

import pytest
import torch
import yaml
from qcardia.inference import InferenceConfig
from qcardia.inference.model_loader import (
    determine_model_type,
    load_model_from_config,
)
from qcardia.series import BaseSeries
from qcardia_models.config import get_model_config
from qcardia_models.models import EncoderMLP2d, UNet2d

DEMO = Path(__file__).parents[2] / "qcardia-models" / "demo"
UNET = {
    "nr_image_channels": 1,
    "channels_list": [8, 16],
    "nr_output_classes": 4,
    "nr_output_scales": -1,
}
NEW = {"model": {"name": "unet2d", "unet": UNET}}
OLD_UNET = {"unet": UNET}
OLD_ENCODER = {
    "encoder": {"nr_image_channels": 1, "channels_list": [8]},
    "mlp": {"channels_list": [4]},
}
DATA = {"target_size": [64, 64], "target_pixdim": [1.0, 1.0]}


def _wandb_wrap(config):
    return {k: {"desc": None, "value": v} for k, v in config.items()}


def test_get_model_config_returns_the_section():
    assert get_model_config(NEW) is NEW["model"]


def test_model_section_needs_a_name():
    with pytest.raises(ValueError, match="no 'name'"):
        get_model_config({"model": {"unet": UNET}})


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (OLD_UNET, ["'unet'", "name: unet2d", "  unet:"]),
        (OLD_ENCODER, ["'encoder'", "name: encoder_mlp2d", "  encoder:", "  mlp:"]),
    ],
)
def test_old_layout_raises_with_the_fix(config, expected):
    with pytest.raises(ValueError, match="no longer supported") as error:
        get_model_config(config)
    for text in expected:
        assert text in str(error.value)


def test_missing_section():
    with pytest.raises(ValueError, match="no 'model' section"):
        get_model_config({"data": {}})


def test_demo_configs_build_their_models():
    for name in ("unet-config.yaml", "train-demo-config.yaml"):
        model = get_model_config(yaml.safe_load((DEMO / name).read_text()))
        assert model["name"] == "unet2d"
        unet = model["unet"]
        UNet2d(
            nr_input_channels=unet["nr_image_channels"],
            channels_list=unet["channels_list"],
            nr_output_classes=unet["nr_output_classes"],
            nr_output_scales=unet["nr_output_scales"],
        )
    model = get_model_config(
        yaml.safe_load((DEMO / "encodermlp-config.yaml").read_text())
    )
    assert model["name"] == "encoder_mlp2d"
    EncoderMLP2d(
        nr_input_channels=model["encoder"]["nr_image_channels"],
        encoder_channels_list=model["encoder"]["channels_list"],
        mlp_channels_list=model["mlp"]["channels_list"],
    )


@pytest.mark.parametrize("wrap", [False, True])
def test_inference_config(wrap):
    prepare = _wandb_wrap if wrap else (lambda config: config)
    config = InferenceConfig(prepare({**NEW, "data": DATA}))
    assert config.channels_list == [8, 16]
    assert config.nr_classes == 4
    with pytest.raises(ValueError, match="'unet'"):
        InferenceConfig(prepare({**OLD_UNET, "data": DATA}))


def test_series_reads_the_config(tmp_path):
    (tmp_path / "files").mkdir()
    path = tmp_path / "files" / "config.yaml"
    path.write_text(yaml.safe_dump(NEW))
    config = BaseSeries._get_config(None, tmp_path)
    assert config["model"]["unet"]["nr_output_classes"] == 4
    path.write_text(yaml.safe_dump(OLD_UNET))
    with pytest.raises(ValueError, match="'unet'"):
        BaseSeries._get_config(None, tmp_path)


def test_model_loader(tmp_path):
    reference = UNet2d(1, [8, 16], 4, -1)
    torch.save(reference.state_dict(), tmp_path / "last_model.pt")
    model = load_model_from_config({**NEW, "data": DATA}, tmp_path)
    assert model.state_dict().keys() == reference.state_dict().keys()
    assert determine_model_type(NEW) == "unet"
    with pytest.raises(ValueError, match="'unet'"):
        load_model_from_config({**OLD_UNET, "data": DATA}, tmp_path)
    with pytest.raises(ValueError, match="'unet'"):
        determine_model_type(OLD_UNET)


def test_series_reads_a_wandb_wrapped_config(tmp_path):
    (tmp_path / "files").mkdir()
    path = tmp_path / "files" / "config.yaml"
    wrapped = {key: {"desc": None, "value": value} for key, value in NEW.items()}
    path.write_text(yaml.safe_dump(wrapped))
    BaseSeries._get_config(None, tmp_path)
    wrapped_old = {key: {"desc": None, "value": v} for key, v in OLD_UNET.items()}
    path.write_text(yaml.safe_dump(wrapped_old))
    with pytest.raises(ValueError, match="'unet'"):
        BaseSeries._get_config(None, tmp_path)
