"""CPU tests for the captioning decoders, model, training loop and inference (tiny, random weights)."""

import json

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.captioning.dataset import collate_captions
from src.captioning.decoder import AttentionLSTMDecoder, ShowTellDecoder
from src.captioning.inference import caption_image, caption_with_attention, load_captioning_model
from src.captioning.model import CaptioningModel, build_captioning_model
from src.captioning.train import (
    caption_loss,
    checkpoint_state,
    load_checkpoint,
    load_train_config,
    save_checkpoint,
    train,
)
from src.captioning.vocabulary import END_ID, PAD_ID, START_ID, Vocabulary
from src.models.visual_encoder import VisualEncoder

CAPTIONS = ["a red bird with black wings", "a small blue bird with a short beak"]
SMALL = {"embed_dim": 16, "hidden_dim": 32, "attention_dim": 16, "dropout": 0.0}
B, T, V, P = 3, 7, 20, 49


@pytest.fixture(scope="module")
def vocab():
    return Vocabulary.build(CAPTIONS, min_freq=1, max_len=12)


def decoders(vocab_size=V):
    return {
        "show_tell": ShowTellDecoder(vocab_size, embed_dim=16, hidden_dim=32, dropout=0.0),
        "attention": AttentionLSTMDecoder(vocab_size, embed_dim=16, hidden_dim=32, attention_dim=16, dropout=0.0),
    }


def features_for(name, batch=B):
    return torch.randn(batch, 512) if name == "show_tell" else torch.randn(batch, P, 512)


def assert_valid_sequences(sequences, batch, max_len):
    assert isinstance(sequences, list) and len(sequences) == batch
    for sequence in sequences:
        assert isinstance(sequence, list) and all(isinstance(t, int) for t in sequence)
        assert sequence[0] == START_ID
        assert 2 <= len(sequence) <= max_len
        assert START_ID not in sequence[1:]
        assert END_ID not in sequence[:-1]  # END only as the last token


# --- decoders ---------------------------------------------------------------


def test_decoder_output_shapes():
    torch.manual_seed(0)
    captions_in = torch.randint(4, V, (B, T))
    show_tell, attention = decoders().values()

    logits = show_tell(features_for("show_tell"), captions_in)
    assert logits.shape == (B, T, V)

    logits, alphas = attention(features_for("attention"), captions_in)
    assert logits.shape == (B, T, V)
    assert alphas.shape == (B, T, P)
    assert torch.allclose(alphas.sum(dim=2), torch.ones(B, T))


def test_decoders_reject_wrong_feature_shape():
    show_tell, attention = decoders().values()
    with pytest.raises(ValueError):
        show_tell(torch.randn(B, P, 512), torch.zeros(B, T, dtype=torch.long))
    with pytest.raises(ValueError):
        attention(torch.randn(B, 512), torch.zeros(B, T, dtype=torch.long))


@pytest.mark.parametrize("name", ["show_tell", "attention"])
@pytest.mark.parametrize("beam_size", [1, 3])
def test_generate_returns_valid_sequences(name, beam_size):
    torch.manual_seed(0)
    decoder = decoders()[name].eval()
    sequences = decoder.generate(features_for(name), max_len=9, beam_size=beam_size)
    assert_valid_sequences(sequences, B, 9)


@pytest.mark.parametrize("name", ["show_tell", "attention"])
@pytest.mark.parametrize("beam_size", [1, 3])
def test_generate_stops_at_end(name, beam_size):
    decoder = decoders()[name].eval()
    with torch.no_grad():
        decoder.fc.bias.zero_()
        decoder.fc.bias[END_ID] = 100.0  # END is always the most likely token
    assert decoder.generate(features_for(name), max_len=9, beam_size=beam_size) == [[START_ID, END_ID]] * B


@pytest.mark.parametrize("name", ["show_tell", "attention"])
def test_generate_respects_max_len_when_end_never_comes(name):
    decoder = decoders()[name].eval()
    with torch.no_grad():
        decoder.fc.bias.zero_()
        decoder.fc.bias[END_ID] = -100.0
    for beam_size in (1, 2):
        sequences = decoder.generate(features_for(name), max_len=6, beam_size=beam_size)
        assert all(len(s) == 6 and END_ID not in s for s in sequences)


@pytest.mark.parametrize("name", ["show_tell", "attention"])
def test_beam_size_one_equals_greedy(name):
    torch.manual_seed(1)
    decoder = decoders()[name].eval()
    features = features_for(name, batch=4)
    greedy = decoder._greedy(features, 10, START_ID, END_ID)
    beam_one = [decoder._beam_search(features[i : i + 1], 10, START_ID, END_ID, 1) for i in range(4)]
    assert beam_one == greedy
    assert decoder.generate(features, max_len=10, beam_size=1) == greedy


def test_generate_rejects_bad_arguments():
    decoder = decoders()["show_tell"]
    with pytest.raises(ValueError):
        decoder.generate(features_for("show_tell"), max_len=1)
    with pytest.raises(ValueError):
        decoder.generate(features_for("show_tell"), beam_size=0)


# --- loss -------------------------------------------------------------------


def test_loss_ignores_pad_positions():
    torch.manual_seed(0)
    targets = torch.tensor([[5, 6, END_ID, PAD_ID, PAD_ID], [7, 8, 9, 6, END_ID]])
    logits = torch.randn(2, 5, V)
    alphas = torch.softmax(torch.randn(2, 5, P), dim=2)
    total, cross_entropy = caption_loss(logits, targets, alphas, alpha_c=1.0)

    changed_logits, changed_alphas = logits.clone(), alphas.clone()
    changed_logits[0, 3:] = torch.randn(2, V) * 50  # only positions whose target is <PAD>
    changed_alphas[0, 3:] = torch.softmax(torch.randn(2, P), dim=1)
    total2, cross_entropy2 = caption_loss(changed_logits, targets, changed_alphas, alpha_c=1.0)
    assert cross_entropy2 == pytest.approx(cross_entropy.item())
    assert total2 == pytest.approx(total.item())

    valid = targets != PAD_ID
    expected = torch.nn.functional.cross_entropy(logits[valid], targets[valid])
    assert cross_entropy == pytest.approx(expected.item())


def test_attention_regularisation_term():
    targets = torch.tensor([[5, END_ID]])
    logits = torch.zeros(1, 2, V)
    alphas = torch.full((1, 2, 4), 0.25)  # each position gets 0.5 attention in total
    total, cross_entropy = caption_loss(logits, targets, alphas, alpha_c=2.0)
    assert (total - cross_entropy).item() == pytest.approx(2.0 * 0.25)
    assert caption_loss(logits, targets, alphas, alpha_c=0.0)[0] == pytest.approx(cross_entropy.item())


# --- model: frozen encoder --------------------------------------------------


def small_model(name, vocab_size=V, encoder_checkpoint=None):
    return build_captioning_model({"decoder": name, **SMALL}, vocab_size, encoder_checkpoint)


@pytest.mark.parametrize("name", ["show_tell", "attention"])
def test_encoder_is_frozen_and_gets_no_gradients(name):
    torch.manual_seed(0)
    model = small_model(name)
    model.train()
    assert not model.encoder.training
    assert all(not m.training for m in model.encoder.modules())
    assert all(not p.requires_grad for p in model.encoder.parameters())
    bn_before = model.encoder.backbone.bn1.running_mean.clone()

    images = torch.rand(2, 3, 64, 64)
    captions = torch.randint(4, V, (2, 6))
    logits, alphas = model(images, captions[:, :-1])
    total, _ = caption_loss(logits, captions[:, 1:], alphas)
    total.backward()

    assert all(p.grad is None for p in model.encoder.parameters())
    assert all(p.grad is not None for p in model.decoder.parameters() if p.requires_grad and p.dim() > 1)
    assert torch.equal(model.encoder.backbone.bn1.running_mean, bn_before)
    assert {id(p) for p in model.trainable_parameters()} == {id(p) for p in model.decoder.parameters()}


def test_extract_features_shapes():
    model = small_model("attention")
    assert model.extract_features(torch.rand(2, 3, 224, 224)).shape == (2, 49, 512)
    model = small_model("show_tell")
    features = model.extract_features(torch.rand(2, 3, 224, 224))
    assert features.shape == (2, 512) and not features.requires_grad


def test_build_rejects_unknown_decoder():
    with pytest.raises(ValueError):
        build_captioning_model({"decoder": "transformer"}, V, None)


@pytest.mark.parametrize("name", ["show_tell", "attention"])
def test_overfit_two_samples(name):
    torch.manual_seed(0)
    model = small_model(name)
    # Two clearly different images (a random encoder maps two noise images to almost the same features).
    images = torch.stack([torch.full((3, 64, 64), 0.2), torch.full((3, 64, 64), 0.8)])
    captions = torch.tensor([[START_ID, 5, 6, 7, 8, END_ID], [START_ID, 9, 10, 11, END_ID, PAD_ID]])
    optimizer = torch.optim.Adam(model.trainable_parameters(), lr=1e-2)
    losses = []
    for _ in range(30):
        logits, alphas = model(images, captions[:, :-1])
        total, cross_entropy = caption_loss(logits, captions[:, 1:], alphas, alpha_c=0.0)
        optimizer.zero_grad()
        total.backward()
        optimizer.step()
        losses.append(cross_entropy.item())
    assert losses[-1] < 0.2 * losses[0]
    model.eval()
    assert model.generate(images, max_len=8) == [captions[0].tolist(), captions[1].tolist()[:-1]]


# --- checkpoints and training loop ------------------------------------------


@pytest.fixture(scope="module")
def encoder_file(tmp_path_factory):
    """A random encoder saved like the M1 checkpoint, so the real loading and SHA-256 path is used."""
    torch.manual_seed(123)
    path = tmp_path_factory.mktemp("encoder") / "encoder.pth"
    torch.save(VisualEncoder().backbone.state_dict(), path)
    return path


class FakeCaptions(Dataset):
    def __init__(self, vocab, n=4):
        self.items = []
        for i in range(n):
            text = CAPTIONS[i % 2]
            self.items.append({
                "image": torch.full((3, 64, 64), 0.2 + 0.6 * (i % 2)),
                "caption_ids": torch.tensor(vocab.encode(text)),
                "references": [text],
                "image_id": i,
            })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def fake_loaders(vocab):
    loader = DataLoader(FakeCaptions(vocab), batch_size=2, collate_fn=collate_captions)
    return loader, loader, vocab


def tiny_config(tmp_path, **overrides):
    config = load_train_config(None, {
        "decoder": "attention", **SMALL, "epochs": 1, "learning_rate": 1e-2,
        "output_dir": str(tmp_path), "tracking": {"enabled": False}, **overrides,
    })
    return config


def test_checkpoint_save_load_gives_identical_outputs(tmp_path, vocab, encoder_file):
    torch.manual_seed(0)
    config = tiny_config(tmp_path)
    model = build_captioning_model(config, len(vocab), encoder_file).eval()
    optimizer = torch.optim.Adam(model.trainable_parameters())
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    progress = {"best_score": 0.5, "best_epoch": 1, "epochs_without_improvement": 0, "history": []}
    encoder_info = {"checkpoint_path": str(encoder_file), "sha256": None}
    path = tmp_path / "best.pt"
    save_checkpoint(path, checkpoint_state(model, optimizer, scaler, None, 1, progress, config, vocab, encoder_info))

    loaded, loaded_vocab = load_captioning_model(path, device="cpu", encoder_checkpoint=encoder_file)
    assert loaded_vocab == vocab
    images = torch.rand(2, 3, 64, 64)
    captions_in = torch.randint(4, len(vocab), (2, 5))
    with torch.no_grad():
        expected, loaded_out = model(images, captions_in), loaded(images, captions_in)
    assert torch.equal(expected[0], loaded_out[0]) and torch.equal(expected[1], loaded_out[1])
    assert model.generate(images, beam_size=2) == loaded.generate(images, beam_size=2)


def test_load_rejects_a_different_encoder(tmp_path, vocab, encoder_file):
    config = tiny_config(tmp_path)
    model = build_captioning_model(config, len(vocab), encoder_file)
    optimizer = torch.optim.Adam(model.trainable_parameters())
    progress = {"best_score": 0.0, "best_epoch": 1, "epochs_without_improvement": 0, "history": []}
    state = checkpoint_state(model, optimizer, torch.amp.GradScaler("cuda", enabled=False), None, 1, progress, config, vocab,
                             {"checkpoint_path": str(encoder_file), "sha256": "0" * 64})
    save_checkpoint(tmp_path / "x.pt", state)
    with pytest.raises(ValueError, match="SHA-256"):
        load_captioning_model(tmp_path / "x.pt", device="cpu", encoder_checkpoint=encoder_file)


def test_train_writes_outputs_and_resume_restores_epoch(tmp_path, vocab, encoder_file):
    config = tiny_config(tmp_path)
    summary = train(config, loaders=fake_loaders(vocab), encoder_checkpoint=encoder_file)
    run_dir = tmp_path / "captioning_attention"
    for name in ("last.pt", "best.pt", "history.json", "curves.png", "summary.json"):
        assert (run_dir / name).is_file(), name
    assert summary["epochs_trained"] == 1 and summary["best_epoch"] == 1
    last = load_checkpoint(run_dir / "last.pt")
    assert last["epoch"] == 1 and last["encoder"]["sha256"] is not None
    history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    assert {"train_loss", "val_loss", "cider", "bleu_4", "rouge_l", "distinct_captions", "lr"} <= set(history[0])

    with pytest.raises(FileExistsError):  # never overwrite a run by accident
        train(config, loaders=fake_loaders(vocab), encoder_checkpoint=encoder_file)

    config["epochs"] = 2
    summary = train(config, resume=True, loaders=fake_loaders(vocab), encoder_checkpoint=encoder_file)
    last = load_checkpoint(run_dir / "last.pt")
    assert last["epoch"] == 2 and [row["epoch"] for row in last["history"]] == [1, 2]
    assert summary["epochs_trained"] == 2


def test_resume_without_last_checkpoint_fails(tmp_path, vocab, encoder_file):
    with pytest.raises(FileNotFoundError):
        train(tiny_config(tmp_path), resume=True, loaders=fake_loaders(vocab), encoder_checkpoint=encoder_file)


def test_early_stopping(tmp_path, vocab, encoder_file):
    config = tiny_config(tmp_path, decoder="show_tell", epochs=10, patience=1, learning_rate=0.0,
                         lr_scheduler={"enabled": False})
    summary = train(config, loaders=fake_loaders(vocab), encoder_checkpoint=encoder_file)
    assert summary["epochs_trained"] == 2  # lr 0: CIDEr-D never improves after epoch 1


def test_train_logs_once_to_mlflow(tmp_path, vocab, encoder_file):
    mlflow = pytest.importorskip("mlflow")
    from src.captioning.train import log_to_mlflow

    config = tiny_config(tmp_path, tracking={"enabled": True})
    summary = train(config, loaders=fake_loaders(vocab), encoder_checkpoint=encoder_file)
    db = tmp_path / "mlflow" / "mlflow.db"
    assert db.is_file()
    history = load_checkpoint(tmp_path / "captioning_attention" / "last.pt")["history"]
    assert log_to_mlflow(tmp_path / "captioning_attention", config, history, summary) is False  # already logged

    mlflow.set_tracking_uri(f"sqlite:///{db.as_posix()}")
    client = mlflow.tracking.MlflowClient()
    runs = client.search_runs([client.get_experiment_by_name("captioning").experiment_id])
    assert len(runs) == 1
    run = runs[0]
    assert run.data.params["decoder"] == "attention" and run.data.tags["task"] == "captioning"
    assert run.data.tags["best_checkpoint"].endswith("best.pt")
    assert "cider" in run.data.metrics and "best_val_cider" in run.data.metrics
    from src.tracking.mlflow_tracking import _dispose_mlflow_store

    _dispose_mlflow_store()


# --- config -----------------------------------------------------------------


def test_train_config_file_and_overrides():
    config = load_train_config("configs/captioning_train.yaml")
    assert config["decoder"] == "attention" and config["run_name"] == "captioning_attention"
    assert (config["embed_dim"], config["hidden_dim"], config["attention_dim"], config["dropout"]) == (256, 512, 256, 0.5)
    assert config["learning_rate"] == pytest.approx(4e-4) and config["patience"] == 5 and config["alpha_c"] == 1.0
    config = load_train_config("configs/captioning_train.yaml", {"decoder": "show_tell", "epochs": 3, "output_dir": None})
    assert config["run_name"] == "captioning_show_tell" and config["epochs"] == 3
    assert config["output_dir"] == "outputs/captioning/runs"
    with pytest.raises(ValueError):
        load_train_config(None, {"learning_rat": 1.0})
    with pytest.raises(ValueError):
        load_train_config(None, {"decoder": "gru"})


# --- inference --------------------------------------------------------------


def test_caption_image_and_attention_maps(tmp_path, vocab):
    torch.manual_seed(0)
    image = Image.new("RGB", (300, 200), (200, 30, 30))
    model = small_model("attention", len(vocab)).eval()
    caption = caption_image(model, vocab, image, beam_size=2)
    assert isinstance(caption, str)

    path = tmp_path / "bird.png"
    image.save(path)
    assert caption_image(model, vocab, path, beam_size=2) == caption

    words, maps = caption_with_attention(model, vocab, image, beam_size=2)
    assert maps.shape == (len(words), 7, 7)
    assert torch.allclose(maps.sum(dim=(1, 2)), torch.ones(len(words)))
    with pytest.raises(ValueError):
        caption_with_attention(small_model("show_tell", len(vocab)), vocab, image)
