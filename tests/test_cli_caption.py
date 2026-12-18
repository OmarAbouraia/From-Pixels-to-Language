"""CLI tests for --task caption (train / predict / evaluate). CPU only, random weights."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import yaml
from PIL import Image

from src import cli
from src.captioning.model import build_captioning_model
from src.captioning.train import checkpoint_state, file_sha256, load_train_config, save_checkpoint
from src.captioning.vocabulary import Vocabulary
from src.models.visual_encoder import VisualEncoder

ROOT = Path(__file__).resolve().parents[1]
TRAIN_CONFIG = str(ROOT / "configs" / "captioning_train.yaml")


@pytest.fixture(scope="module")
def caption_checkpoint(tmp_path_factory):
    """A tiny trained-format checkpoint whose config points at a random encoder in a temp folder."""
    tmp = tmp_path_factory.mktemp("caption_cli")
    torch.manual_seed(0)
    encoder_file = tmp / "encoder.pth"
    torch.save(VisualEncoder().backbone.state_dict(), encoder_file)
    encoder_config = tmp / "milestone_2.yaml"
    encoder_config.write_text(yaml.safe_dump({"encoder": {"checkpoint_path": str(encoder_file)}}), encoding="utf-8")

    vocab = Vocabulary.build(["a red bird with black wings", "a small blue bird"], min_freq=1, max_len=12)
    config = load_train_config(None, {"decoder": "attention", "embed_dim": 16, "hidden_dim": 32, "attention_dim": 16,
                                      "encoder_config": str(encoder_config), "output_dir": str(tmp)})
    model = build_captioning_model(config, len(vocab), encoder_file)
    optimizer = torch.optim.Adam(model.trainable_parameters())
    progress = {"best_score": 0.1, "best_epoch": 1, "epochs_without_improvement": 0, "history": []}
    state = checkpoint_state(model, optimizer, torch.amp.GradScaler("cuda", enabled=False), None, 1, progress, config,
                             vocab, {"checkpoint_path": str(encoder_file), "sha256": file_sha256(encoder_file)})
    path = tmp / "best.pt"
    save_checkpoint(path, state)
    image = tmp / "bird.png"
    Image.new("RGB", (240, 180), (180, 40, 40)).save(image)
    return path, image


# --- train ------------------------------------------------------------------


def test_train_caption_delegates_with_overrides():
    with patch("src.captioning.train.train", return_value={"best_epoch": 1}) as run:
        code = cli.main(["train", "--task", "caption", "--config", TRAIN_CONFIG, "--decoder", "show_tell",
                         "--epochs", "2", "--output-dir", "/drive/runs", "--resume"])
    assert code == 0
    config = run.call_args.args[0]
    assert config["decoder"] == "show_tell" and config["run_name"] == "captioning_show_tell_v2"
    assert config["epochs"] == 2 and config["output_dir"] == "/drive/runs"
    assert config["learning_rate"] == pytest.approx(4e-4)          # from the YAML file
    assert run.call_args.kwargs["resume"] is True


def test_train_caption_defaults_and_rejected_flags():
    with patch("src.captioning.train.train", return_value={}) as run:
        assert cli.main(["train", "--task", "caption", "--config", TRAIN_CONFIG]) == 0
    assert run.call_args.args[0]["decoder"] == "attention" and run.call_args.kwargs["resume"] is False
    with pytest.raises(SystemExit):
        cli.main(["train", "--task", "caption", "--config", TRAIN_CONFIG, "--weight-decay", "0.1"])


def test_caption_flags_are_rejected_for_classification():
    config = str(ROOT / "configs" / "classification_fine_tuning.yaml")
    with patch("src.transfer_learning.train.run_experiment") as run:
        with pytest.raises(SystemExit):
            cli.main(["train", "--config", config, "--decoder", "attention"])
        with pytest.raises(SystemExit):
            cli.main(["train", "--config", config, "--resume"])
    run.assert_not_called()
    with pytest.raises(SystemExit):
        cli.main(["evaluate", "--checkpoint", "x.pth", "--split", "test"])


def test_tune_and_gradcam_still_accept_only_classification():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["tune", "--task", "caption", "--config", "x.yaml"])
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["gradcam", "--task", "caption", "--checkpoint", "x.pth"])


# --- predict ----------------------------------------------------------------


def test_predict_caption_end_to_end(caption_checkpoint, capsys):
    checkpoint, image = caption_checkpoint
    code = cli.main(["predict", "--task", "caption", "--checkpoint", str(checkpoint), "--image", str(image),
                     "--device", "cpu", "--beam-size", "2", "--length-penalty", "0.7"])
    assert code == 0
    output = capsys.readouterr().out
    assert f"Image: {image}" in output and "Caption:" in output


def test_predict_caption_forwards_decoding_options(caption_checkpoint):
    checkpoint, image = caption_checkpoint
    with patch("src.captioning.inference.caption_image", return_value="a bird") as caption:
        cli.main(["predict", "--task", "caption", "--checkpoint", str(checkpoint), "--image", str(image),
                  "--device", "cpu", "--length-penalty", "0.5"])
    assert caption.call_args.kwargs == {"beam_size": 3, "length_penalty": 0.5}
    with pytest.raises(SystemExit):
        cli.main(["predict", "--task", "caption", "--checkpoint", str(checkpoint), "--image", str(image),
                  "--class-names", "names.json"])


# --- evaluate ---------------------------------------------------------------


def test_evaluate_caption_delegates():
    result = {"metrics": {"cider": 0.5}}
    with patch("src.captioning.inference.evaluate_checkpoint", return_value=result) as evaluate:
        code = cli.main(["evaluate", "--task", "caption", "--checkpoint", "run/best.pt", "--split", "test",
                         "--beam-size", "5", "--length-penalty", "0.7", "--output-dir", "out"])
    assert code == 0
    assert evaluate.call_args.args == ("run/best.pt",)
    assert evaluate.call_args.kwargs == {"split": "test", "beam_size": 5, "output_dir": "out", "length_penalty": 0.7}

    with patch("src.captioning.inference.evaluate_checkpoint", return_value=result) as evaluate:
        cli.main(["evaluate", "--task", "caption", "--checkpoint", "run/best.pt"])
    assert evaluate.call_args.kwargs["split"] == "val" and evaluate.call_args.kwargs["beam_size"] == 3


def test_evaluate_caption_select_decoding_delegates():
    result = {"chosen": {"beam_size": 1, "length_penalty": 0.0, "reason": "x"}, "test": {"cider": 0.4}}
    with patch("src.captioning.inference.select_decoding", return_value=result) as select:
        code = cli.main(["evaluate", "--task", "caption", "--checkpoint", "run/best.pt", "--select-decoding",
                         "--min-distinct-ratio", "0.2"])
    assert code == 0
    assert select.call_args.args == ("run/best.pt",)
    assert select.call_args.kwargs == {"min_distinct_ratio": 0.2, "output_dir": None}
    with pytest.raises(SystemExit):
        cli.main(["evaluate", "--task", "caption", "--checkpoint", "run/best.pt", "--select-decoding", "--split", "test"])
    with pytest.raises(SystemExit):
        cli.main(["evaluate", "--checkpoint", "x.pth", "--select-decoding"])


def test_train_caption_accepts_the_transformer():
    with patch("src.captioning.train.train", return_value={}) as run:
        assert cli.main(["train", "--task", "caption", "--config", TRAIN_CONFIG, "--decoder", "transformer"]) == 0
    assert run.call_args.args[0]["decoder"] == "transformer"
    assert run.call_args.args[0]["run_name"] == "captioning_transformer_v2"


def test_evaluate_caption_uses_the_requested_device():
    with patch("src.captioning.inference.evaluate_checkpoint", return_value={"metrics": {}}) as evaluate:
        cli.main(["evaluate", "--task", "caption", "--checkpoint", "run/best.pt", "--device", "cpu"])
    assert evaluate.call_args.kwargs["device"] == torch.device("cpu")
    with patch("src.captioning.inference.load_captioning_model", side_effect=FileNotFoundError("x")) as load:
        with pytest.raises(SystemExit):
            cli.main(["evaluate", "--task", "caption", "--checkpoint", "run/best.pt", "--device", "cpu"])
    assert load.call_args.kwargs["device"] == torch.device("cpu")


def test_select_decoding_rejects_a_fixed_beam_size():
    with patch("src.captioning.inference.select_decoding") as select:
        with pytest.raises(SystemExit):
            cli.main(["evaluate", "--task", "caption", "--checkpoint", "run/best.pt", "--select-decoding",
                      "--beam-size", "5"])
    select.assert_not_called()
