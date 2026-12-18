"""CLI tests: argument parsing, config handling and an end-to-end predict run."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from src import cli
from src.models import build_classifier

ROOT = Path(__file__).resolve().parents[1]


class CLITests(unittest.TestCase):
    def test_all_configs_load(self):
        for path in (ROOT / "configs").glob("*.yaml"):
            config = cli.load_config(path)
            # Milestone 2 configs (milestone_2, captioning*) have no "task" key.
            if config.get("task") != "classification" and not path.name.startswith("classification_"):
                continue
            self.assertEqual(config["task"], "classification", path.name)

    def test_train_calls_existing_pipeline_with_config_and_overrides(self):
        config = ROOT / "configs" / "classification_fine_tuning.yaml"
        with patch("src.transfer_learning.train.run_experiment") as run, \
                patch("src.tracking.log_runs") as track:
            code = cli.main(["train", "--config", str(config), "--epochs", "1"])
        self.assertEqual(code, 0)
        track.assert_called_once()                        # tracking enabled in config
        self.assertEqual(track.call_args.args[1], "outputs/mlflow")
        kwargs = run.call_args.kwargs
        self.assertEqual(kwargs["mode"], "fine_tuning")
        self.assertEqual(kwargs["epochs"], 1)            # override wins
        self.assertEqual(kwargs["learning_rate"], 0.0001)

    def test_train_scratch_reports_not_connected(self):
        config = ROOT / "configs" / "classification_scratch.yaml"
        self.assertEqual(cli.main(["train", "--config", str(config)]), 2)

    def test_predict_end_to_end(self):
        torch.manual_seed(0)
        model = build_classifier("resnet18", pretrained=False)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "best_model.pth"
            torch.save({"epoch": 3, "model_state_dict": model.state_dict(),
                        "mode": "fine_tuning"}, ckpt)
            image = Path(tmp) / "bird.png"
            Image.new("RGB", (256, 256), (10, 200, 30)).save(image)
            names = Path(tmp) / "names.json"
            names.write_text(str([f"s{i}" for i in range(200)]).replace("'", '"'))
            out = Path(tmp) / "pred.json"

            code = cli.main(["predict", "--checkpoint", str(ckpt), "--image",
                             str(image), "--class-names", str(names),
                             "--device", "cpu", "--top-k", "3", "--json", str(out)])
            self.assertEqual(code, 0)
            self.assertTrue(out.exists())


class EvaluateCommandTests(unittest.TestCase):
    def test_evaluate_end_to_end(self):
        from torch.utils.data import DataLoader

        torch.manual_seed(0)
        model = build_classifier("resnet18", pretrained=False)
        samples = [{"image": torch.randn(3, 64, 64), "label": torch.tensor(i)}
                   for i in range(4)]
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "best_model.pth"
            torch.save({"epoch": 7, "model_state_dict": model.state_dict(),
                        "mode": "fine_tuning", "weight_decay": 0.01}, ckpt)
            out = Path(tmp) / "eval"
            with patch("src.cli.get_val_loader",
                       return_value=DataLoader(samples, batch_size=2)), \
                    patch("src.inference.load_class_names",
                          return_value=[f"s{i}" for i in range(200)]):
                code = cli.main(["evaluate", "--checkpoint", str(ckpt),
                                 "--device", "cpu", "--output-dir", str(out)])
            self.assertEqual(code, 0)
            saved = (out / "evaluation_metrics.json").read_text()
            self.assertIn('"weight_decay": 0.01', saved)   # checkpoint info kept
            self.assertTrue((out / "confusion_matrix.csv").exists())

class ColorizationCommandTests(unittest.TestCase):

    def test_train_calls_colorization_pipeline_with_overrides(self):
        config_path = ROOT / "configs" / "colorization.yaml"

        with patch(
            "src.colorization.train.run_colorization_experiment",
            return_value={"best_val_psnr": 20.5},
        ) as mock_train, patch(
            "src.colorization.train.evaluate_test"
        ) as mock_evaluate:

            result = cli.main([
                "train",
                "--task", "colorization",
                "--config", str(config_path),
                "--mode", "finetune",
                "--epochs", "1",
                "--batch-size", "2",
                "--num-workers", "0",
                "--decoder-lr", "0.0005",
                "--encoder-lr", "0.00005",
                "--weight-decay", "0.01",
                "--seed", "123",
                "--max-train-batches", "1",
                "--max-val-batches", "1",
                "--no-amp",
                "--no-input-skip",
                "--resume",
            ])

        self.assertEqual(result, 0)
        mock_train.assert_called_once()
        mock_evaluate.assert_not_called()

        config = mock_train.call_args.args[0]

        self.assertEqual(config["mode"], "finetune")
        self.assertEqual(config["epochs"], 1)
        self.assertEqual(config["batch_size"], 2)
        self.assertEqual(config["num_workers"], 0)
        self.assertEqual(config["decoder_lr"], 0.0005)
        self.assertEqual(config["encoder_lr"], 0.00005)
        self.assertEqual(config["weight_decay"], 0.01)
        self.assertEqual(config["seed"], 123)
        self.assertEqual(config["max_train_batches"], 1)
        self.assertEqual(config["max_val_batches"], 1)
        self.assertFalse(config["amp"])
        self.assertFalse(config["model"]["input_skip"])

        self.assertTrue(mock_train.call_args.kwargs["resume"])

    def test_train_colorization_with_test_runs_test_evaluation(self):
        config_path = ROOT / "configs" / "colorization.yaml"

        with patch(
            "src.colorization.train.run_colorization_experiment",
            return_value={"best_val_psnr": 20.5},
        ) as mock_train, patch(
            "src.colorization.train.evaluate_test",
            return_value={"test_psnr": 19.8},
        ) as mock_evaluate:

            result = cli.main([
                "train",
                "--task", "colorization",
                "--config", str(config_path),
                "--mode", "finetune",
                "--epochs", "1",
                "--test",
            ])

        self.assertEqual(result, 0)
        mock_train.assert_called_once()
        mock_evaluate.assert_called_once()

    def test_test_only_skips_training(self):
        config_path = ROOT / "configs" / "colorization.yaml"

        with patch(
            "src.colorization.train.run_colorization_experiment"
        ) as mock_train, patch(
            "src.colorization.train.evaluate_test",
            return_value={"test_psnr": 19.8},
        ) as mock_evaluate:

            result = cli.main([
                "train",
                "--task", "colorization",
                "--config", str(config_path),
                "--mode", "finetune",
                "--test-only",
            ])

        self.assertEqual(result, 0)
        mock_train.assert_not_called()
        mock_evaluate.assert_called_once()

class ColorizationInferenceTests(unittest.TestCase):

    def test_predict_colorization_saves_output_image(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        import torch
        from PIL import Image

        mock_model = lambda images: torch.ones(
            (1, 3, 8, 8),
            dtype=torch.float32,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)

            input_path = tmp_path / "input.jpg"
            output_path = tmp_path / "output" / "colorized.jpg"

            Image.new("RGB", (32, 32), color=(100, 120, 140)).save(
                input_path
            )

            with (
                patch(
                    "src.colorization.model.load_colorization_model",
                    return_value=(mock_model, {"epoch": 3}),
                ) as mock_loader,
                patch(
                    "src.colorization.dataset.load_input_size",
                    return_value=8,
                ),
                patch(
                    "src.colorization.dataset.get_colorization_transforms",
                    return_value=lambda image: torch.zeros(3, 8, 8),
                ) as mock_transform,
                patch(
                    "src.colorization.dataset.rgb_to_grayscale",
                    return_value=torch.zeros(1, 1, 8, 8),
                ) as mock_grayscale,
            ):
                result = cli.main([
                    "predict",
                    "--task", "colorization",
                    "--checkpoint", "fake_colorization.pth",
                    "--image", str(input_path),
                    "--output", str(output_path),
                    "--device", "cpu",
                ])

            self.assertEqual(result, 0)

            # Check that the checkpoint was loaded.
            mock_loader.assert_called_once()

            # Check that evaluation preprocessing was used.
            mock_transform.assert_called_once_with(
                training=False,
                image_size=8,
            )

            # Check that grayscale conversion was performed.
            mock_grayscale.assert_called_once()

            # Check that the output image was saved correctly.
            self.assertTrue(output_path.exists())

            with Image.open(output_path) as output_image:
                self.assertEqual(output_image.size, (8, 8))
                self.assertEqual(output_image.mode, "RGB")

        
class DemoCommandTests(unittest.TestCase):

    def _create_fake_results(self):
        from PIL import Image

        return {
            "original_image": Image.new("RGB", (8, 8)),
            "classification": {
                "predictions": [
                    {
                        "rank": 1,
                        "class_index": 0,
                        "species": "Black footed Albatross",
                        "probability": 0.95,
                    }
                ],
                "top_prediction": {
                    "rank": 1,
                    "class_index": 0,
                    "species": "Black footed Albatross",
                    "probability": 0.95,
                },
            },
            "colorization": {
                "image": Image.new("RGB", (8, 8), color="red"),
            },
            "captioning": {
                "show_tell": "A bird with brown wings.",
                "attention": "A bird standing on a rock.",
                "transformer": "A brown bird with a long beak.",
                "default_model": "transformer",
                "default_caption": "A brown bird with a long beak.",
            },
        }

    def test_demo_single_image(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch, MagicMock

        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)

            image_path = tmp_path / "bird.jpg"
            Image.new("RGB", (32, 32)).save(image_path)

            output_dir = tmp_path / "outputs"

            fake_pipeline = MagicMock()
            fake_pipeline.run.return_value = self._create_fake_results()

            with (
                patch(
                    "src.demo.pipeline.UnifiedDemoPipeline",
                    return_value=fake_pipeline,
                ) as mock_pipeline,
                patch("src.demo.visualization.visualize_results") as mock_visualize,
                patch("src.demo.visualization.visualize_multiple_results") as mock_multi,
            ):
                result = cli.main([
                    "demo",
                    "--image", str(image_path),
                    "--output-dir", str(output_dir),
                    "--device", "cpu",
                    "--no-show",
                ])

            self.assertEqual(result, 0)

            mock_pipeline.assert_called_once()
            fake_pipeline.run.assert_called_once()

            mock_visualize.assert_called_once()
            mock_multi.assert_not_called()

            self.assertTrue(
                (output_dir / "colorized" / "1_bird_colorized.png").exists()
            )

            self.assertTrue(
                (output_dir / "demo_results.png").parent.exists()
            )

    def test_demo_multiple_images(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch, MagicMock

        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)

            image_paths = [
                tmp_path / "bird_1.jpg",
                tmp_path / "bird_2.jpg",
            ]

            for image_path in image_paths:
                Image.new("RGB", (32, 32)).save(image_path)

            output_dir = tmp_path / "outputs"

            fake_pipeline = MagicMock()
            fake_pipeline.run.return_value = self._create_fake_results()

            with (
                patch(
                    "src.demo.pipeline.UnifiedDemoPipeline",
                    return_value=fake_pipeline,
                ) as mock_pipeline,
                patch("src.demo.visualization.visualize_results") as mock_visualize,
                patch("src.demo.visualization.visualize_multiple_results") as mock_multi,
            ):
                result = cli.main([
                    "demo",
                    "--images",
                    *[str(path) for path in image_paths],
                    "--output-dir", str(output_dir),
                    "--device", "cpu",
                    "--no-show",
                ])

            self.assertEqual(result, 0)

            # Models should be loaded only once for both images.
            mock_pipeline.assert_called_once()

            self.assertEqual(fake_pipeline.run.call_count, 2)

            mock_visualize.assert_not_called()
            mock_multi.assert_called_once()

            self.assertTrue(
                (output_dir / "colorized" / "1_bird_1_colorized.png").exists()
            )

            self.assertTrue(
                (output_dir / "colorized" / "2_bird_2_colorized.png").exists()
            )

    def test_demo_missing_image_raises_error(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_dir = Path(tmp_dir) / "outputs"

            with patch("src.demo.pipeline.UnifiedDemoPipeline") as mock_pipeline:
                with self.assertRaises(SystemExit):
                    cli.main([
                        "demo",
                        "--image", str(Path(tmp_dir) / "missing.jpg"),
                        "--output-dir", str(output_dir),
                        "--no-show",
                    ])

            # Pipeline should not be initialized for invalid input.
            mock_pipeline.assert_not_called()

class CLIArgumentValidationTests(unittest.TestCase):

    def test_classification_rejects_colorization_training_arguments(self):
        with patch("src.transfer_learning.train.run_experiment") as mock_train:
            with self.assertRaises(SystemExit) as context:  
                cli.main([
                "train",
                "--task", "classification",
                "--config", "configs/classification_fine_tuning.yaml",
                "--mode", "finetune",
            ])

        self.assertIn("--mode", str(context.exception))
        mock_train.assert_not_called()

    def test_caption_rejects_colorization_training_arguments(self):
        with self.assertRaises(SystemExit) as context:
            cli.main([
                "train",
                "--task", "caption",
                "--config", "configs/captioning.yaml",
                "--no-amp",
            ])

        self.assertIn("--no-amp", str(context.exception))

    def test_caption_prediction_rejects_output_argument(self):
        with self.assertRaises(SystemExit) as context:
            cli.main([
                "predict",
                "--task", "caption",
                "--checkpoint", "fake.pth",
                "--image", "bird.jpg",
                "--output", "result.jpg",
            ])

        self.assertIn("--output", str(context.exception))

    def test_caption_prediction_rejects_top_k_argument(self):
        with self.assertRaises(SystemExit) as context:
            cli.main([
                "predict",
                "--task", "caption",
                "--checkpoint", "fake.pth",
                "--image", "bird.jpg",
                "--top-k", "3",
            ])

        self.assertIn("--top-k", str(context.exception))

    def test_classification_prediction_rejects_beam_size_argument(self):
        with self.assertRaises(SystemExit) as context:
            cli.main([
                "predict",
                "--task", "classification",
                "--checkpoint", "fake.pth",
                "--image", "bird.jpg",
                "--beam-size", "5",
            ])

        self.assertIn("--beam-size", str(context.exception))

    def test_caption_evaluation_rejects_min_distinct_ratio_without_selection(self):
        with self.assertRaises(SystemExit) as context:
            cli.main([
                "evaluate",
                "--task", "caption",
                "--checkpoint", "fake.pth",
                "--min-distinct-ratio", "0.2",
            ])

        self.assertIn("--min-distinct-ratio", str(context.exception))

    def test_caption_evaluation_rejects_classification_batch_size(self):
        with self.assertRaises(SystemExit) as context:
            cli.main([
                "evaluate",
                "--task", "caption",
                "--checkpoint", "fake.pth",
                "--batch-size", "16",
            ])

        self.assertIn("--batch-size", str(context.exception))

    def test_caption_evaluation_rejects_classification_num_workers(self):
        with self.assertRaises(SystemExit) as context:
            cli.main([
                "evaluate",
                "--task", "caption",
                "--checkpoint", "fake.pth",
                "--num-workers", "2",
            ])

        self.assertIn("--num-workers", str(context.exception))
        
if __name__ == "__main__":
    unittest.main()


class CLIRobustnessTests(unittest.TestCase):
    """Wrong paths and options give one clear error line, not a traceback."""

    def exit_message(self, *argv):
        with self.assertRaises(SystemExit) as context:
            cli.main(list(argv))
        return str(context.exception)

    def test_missing_checkpoint_and_config_messages(self):
        for task in ("classification", "caption", "colorization"):
            message = self.exit_message("predict", "--task", task, "--checkpoint", "no_such.pth",
                                        "--image", "bird.jpg", "--device", "cpu")
            self.assertIn("error:", message)
            self.assertIn("no_such.pth", message)
        self.assertIn("nope.yaml", self.exit_message("train", "--config", "configs/nope.yaml"))

    def test_colorization_missing_config_does_not_train_with_defaults(self):
        with patch("src.colorization.train.run_colorization_experiment") as mock_train:
            message = self.exit_message("train", "--task", "colorization", "--config", "configs/nope.yaml")
        self.assertIn("nope.yaml", message)
        mock_train.assert_not_called()

    def test_colorization_train_device_auto_is_resolved(self):
        with patch("src.colorization.train.run_colorization_experiment", return_value={}) as mock_train:
            cli.main(["train", "--task", "colorization", "--config",
                      str(ROOT / "configs" / "colorization.yaml"), "--device", "auto"])
        torch.device(mock_train.call_args.args[0]["device"])      # "auto" raised RuntimeError here
        self.assertIn(mock_train.call_args.args[0]["device"], ("cpu", "cuda"))

    def test_colorization_prediction_rejects_other_tasks_options(self):
        message = self.exit_message("predict", "--task", "colorization", "--checkpoint", "x.pth",
                                    "--image", "bird.jpg", "--top-k", "3", "--beam-size", "2")
        self.assertIn("--top-k", message)
        self.assertIn("--beam-size", message)

    def test_cuda_without_cuda_is_a_clear_error(self):
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaises(SystemExit) as context:
                cli.resolve_device("cuda")
        self.assertIn("CUDA is not available", str(context.exception))

    def test_demo_rejects_bad_input_before_loading_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            text_file = Path(tmp) / "notes.jpg"
            text_file.write_text("not an image")
            with patch("src.demo.pipeline.UnifiedDemoPipeline") as mock_pipeline:
                message = self.exit_message("demo", "--image", str(text_file), "--no-show", "--output-dir", tmp)
                self.assertIn("cannot identify image file", message)
                self.exit_message("demo", "--image", str(text_file), "--top-k", "0")
            mock_pipeline.assert_not_called()
