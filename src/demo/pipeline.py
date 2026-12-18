"""Unified inference pipeline for bird classification, colorization and captioning."""

from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import ToPILImage

from src.models import load_classifier
from src.inference.predict import (
    get_eval_transform,
    load_class_names,
    predict_tensor,
)

from src.colorization.model import load_colorization_model
from src.colorization.dataset import (
    get_colorization_transforms,
    rgb_to_grayscale,
    load_input_size,
)

from src.captioning.inference import (
    load_captioning_model,
    caption_image,
)
from src.captioning.train import encoder_checkpoint_path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


DEFAULT_CHECKPOINTS = {
    "classification": "checkpoints/classification_resnet18_finetune_best.pth",
    "colorization": "checkpoints/colorization_finetune_best.pth",
    "show_tell": "checkpoints/captioning/show_tell_v2_best.pt",
    "attention": "checkpoints/captioning/attention_v2_best.pt",
    "transformer": "checkpoints/captioning/transformer_v2_best.pt",
}

# The caption checkpoints store only their decoders. The frozen Milestone 1
# encoder they share is a sixth file, whose path is set in this config.
ENCODER_CONFIG = "configs/milestone_2.yaml"


class UnifiedDemoPipeline:
    """Load all trained models once and run unified inference on an image."""

    def __init__(
        self,
        checkpoints=None,
        device=None,
        top_k=5,
        beam_size=3,
        class_names_file=None,
    ):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.top_k = top_k
        self.beam_size = beam_size

        self.checkpoints = DEFAULT_CHECKPOINTS.copy()

        if checkpoints is not None:
            self.checkpoints.update(checkpoints)

        if "encoder" not in self.checkpoints:
            self.checkpoints["encoder"] = encoder_checkpoint_path(
                {"encoder_config": ENCODER_CONFIG}
            )

        self._check_checkpoints()
        encoder_path = self._resolve(self.checkpoints["encoder"])

        print(f"Initializing pipeline on {self.device}...")

        # -------------------------------------------------
        # 1. Classification
        # -------------------------------------------------
        print("Loading classification model...")

        self.classifier, self.classification_metadata = load_classifier(
            checkpoint_path=self._resolve(self.checkpoints["classification"]),
            name="resnet18",
            num_classes=200,
            device=self.device,
        )

        self.classifier.eval()

        self.class_names = load_class_names(
            class_names_file=class_names_file,
            num_classes=200,
        )

        self.classification_transform = get_eval_transform("resnet18")

        # -------------------------------------------------
        # 2. Fine-tuned Colorization
        # -------------------------------------------------
        print("Loading fine-tuned colorization model...")

        self.colorizer, self.colorization_metadata = load_colorization_model(
            path=self._resolve(self.checkpoints["colorization"]),
            device=self.device,
        )

        self.colorizer.eval()

        self.colorization_transform = get_colorization_transforms(
            training=False,
            image_size=load_input_size(),
        )

        self.to_pil = ToPILImage()

        # -------------------------------------------------
        # 3. Captioning Models
        # -------------------------------------------------
        print("Loading Show-Tell v2...")

        self.show_tell_model, self.show_tell_vocab = load_captioning_model(
            checkpoint=self._resolve(self.checkpoints["show_tell"]),
            device=self.device,
            encoder_checkpoint=encoder_path,
        )

        print("Loading Attention v2...")

        self.attention_model, self.attention_vocab = load_captioning_model(
            checkpoint=self._resolve(self.checkpoints["attention"]),
            device=self.device,
            encoder_checkpoint=encoder_path,
        )

        print("Loading Transformer v2...")

        self.transformer_model, self.transformer_vocab = load_captioning_model(
            checkpoint=self._resolve(self.checkpoints["transformer"]),
            device=self.device,
            encoder_checkpoint=encoder_path,
        )

        print("\nAll models loaded successfully!")

    def _check_checkpoints(self):
        """List every missing checkpoint at once, before loading anything."""
        missing = [
            f"  {name}: {self._resolve(path)}"
            for name, path in self.checkpoints.items()
            if not self._resolve(path).is_file()
        ]

        if missing:
            raise FileNotFoundError(
                "missing checkpoint file(s):\n" + "\n".join(missing)
                + "\nCheckpoints are not stored in Git. "
                "See 'Unified demo' in README.md for the expected files."
            )

    @staticmethod
    def _resolve(path):
        """Resolve relative checkpoint paths against the project root."""
        path = Path(path)

        if path.is_absolute():
            return path

        return PROJECT_ROOT / path

    @staticmethod
    def _load_image(image):
        """Accept either an image path or a PIL image."""
        if isinstance(image, Image.Image):
            return image.convert("RGB").copy()

        with Image.open(image) as opened:
            return opened.convert("RGB").copy()

    @torch.inference_mode()
    def predict_classification(self, image):
        """Return the top-k predicted bird species."""
        tensor = self.classification_transform(image)

        predictions = predict_tensor(
            model=self.classifier,
            image_tensor=tensor,
            top_k=self.top_k,
        )

        return [
            {
                "rank": rank,
                "class_index": class_index,
                "species": self.class_names[class_index],
                "probability": probability,
            }
            for rank, (class_index, probability) in enumerate(
                predictions,
                start=1,
            )
        ]

    @torch.inference_mode()
    def predict_colorization(self, image):
        """Generate an RGB colorized image from the input image."""
        rgb_tensor = self.colorization_transform(image)

        grayscale = rgb_to_grayscale(rgb_tensor)
        grayscale = grayscale.unsqueeze(0).to(self.device)

        prediction = self.colorizer(grayscale)

        prediction = prediction.squeeze(0).cpu().clamp(0.0, 1.0)

        return self.to_pil(prediction)

    def predict_captions(self, image):
        """Generate captions using all three captioning architectures."""

        show_tell_caption = caption_image(
            self.show_tell_model,
            self.show_tell_vocab,
            image,
            beam_size=self.beam_size,
        )

        attention_caption = caption_image(
            self.attention_model,
            self.attention_vocab,
            image,
            beam_size=self.beam_size,
        )

        transformer_caption = caption_image(
            self.transformer_model,
            self.transformer_vocab,
            image,
            beam_size=self.beam_size,
        )

        return {
            "show_tell": show_tell_caption,
            "attention": attention_caption,
            "transformer": transformer_caption,
            "default_model": "transformer",
            "default_caption": transformer_caption,
        }

    def run(self, image):
        """Run all five models on one image and return unified results."""

        original_image = self._load_image(image)

        print("\nRunning classification...")
        classification = self.predict_classification(original_image)

        print("Running colorization...")
        colorized_image = self.predict_colorization(original_image)

        print("Generating captions...")
        captions = self.predict_captions(original_image)

        print("\nInference completed!")

        return {
            "original_image": original_image,
            "classification": {
                "predictions": classification,
                "top_prediction": classification[0],
            },
            "colorization": {
                "image": colorized_image,
            },
            "captioning": captions,
        }