"""Check the Kaggle wrapper's split policy without invoking hosted services."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import kaggle_smoke


class StopBeforeTraining(Exception):
    pass


class KaggleWrapperTests(unittest.TestCase):
    def test_model_retention_after_success_and_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            (root / "Videos").mkdir(parents=True)
            (root / "FileList.csv").write_text("FileName,Split,EF\ntrain.avi,TRAIN,55\nval.avi,VAL,55\n", encoding="utf-8")
            (root / "VolumeTracings.csv").write_text(
                "FileName,Frame,X1,Y1,X2,Y2\n" +
                "".join(f"{name}.avi,{frame},1,1,5,5\n" for name in ("train", "val") for frame in (0, 1)), encoding="utf-8")
            for name in ("train", "val"):
                (root / "Videos" / f"{name}.avi").touch()
            for discard, success in ((False, True), (True, True), (True, False)):
                with self.subTest(discard=discard, success=success):
                    output = Path(tmp) / f"output-{discard}-{success}"
                    argv = ["kaggle_smoke", "--data-root", str(root), "--dataset-version", "fixture v1",
                            "--output-dir", str(output)]
                    if discard:
                        argv.append("--discard-model-files")
                    names = ["best_local_unet_echonet.pth", "best_local_unet_echonet_state_dict.pth"]
                    def run_training(command, **kwargs):
                        for name in names + ["validation_predictions.csv", "run_summary.txt"]:
                            (output / name).write_text("fixture", encoding="utf-8")
                        return SimpleNamespace(stdout=iter([]), wait=lambda: 0 if success else 1)
                    clean_git = SimpleNamespace(returncode=0, stdout="revision")
                    # The status command must report a clean checkout.
                    git_results = [clean_git, SimpleNamespace(returncode=0, stdout="")]
                    with patch.object(sys, "argv", argv), patch.object(kaggle_smoke.subprocess, "run", side_effect=git_results), \
                         patch.object(kaggle_smoke.subprocess, "Popen", side_effect=run_training):
                        if success:
                            kaggle_smoke.main()
                        else:
                            with self.assertRaisesRegex(RuntimeError, "Training failed"):
                                kaggle_smoke.main()
                    for name in names:
                        self.assertEqual((output / name).exists(), not (discard and success))
                    self.assertTrue((output / "validation_predictions.csv").exists())
                    if success:
                        provenance = json.loads((output / "smoke_provenance.json").read_text(encoding="utf-8"))
                        self.assertEqual(provenance["model_files_retained"], not discard)

    def test_notebook_settings_generate_configs_with_overrides(self):
        notebook = json.loads(Path("notebooks/01_kaggle_training.ipynb").read_text(encoding="utf-8"))
        cell = next("".join(c["source"]) for c in notebook["cells"]
                    if c["cell_type"] == "code" and "SMOKE_OVERRIDES =" in "".join(c["source"]))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cell = cell.replace('/kaggle/working/echo_ef_', str(root / 'echo_ef_').replace('\\', '/'))
            cell = cell.replace("'batch_size': 4", "'batch_size': 2", 1)
            cell = cell.replace("'train_limit': 16", "'train_limit': None", 1)
            cell = cell.replace("'architecture': 'local_unet'", "'architecture': 'deeplabv3_plus'", 1)
            scope = {"SMOKE_CONFIG": Path("configs/kaggle_smoke.json"),
                     "FULL_CONFIG": Path("configs/full.json"), "DATA_ROOT": root / "data",
                     "SMOKE_OUTPUT": root / "smoke", "FULL_OUTPUT": root / "full", "Path": Path,
                     "PAIRED_INIT_CHECKPOINT": None}
            exec(compile(cell, "notebook settings", "exec"), scope)
            smoke = kaggle_smoke.load_config_settings(scope["SMOKE_RUN_CONFIG"])
            self.assertEqual(smoke["batch_size"], 2)
            self.assertIsNone(smoke["train_limit"])
            self.assertEqual(smoke["architecture"], "deeplabv3_plus")
            resolved = kaggle_smoke.config_from_args(["--config", str(scope["SMOKE_RUN_CONFIG"]), "--validation-only"])
            self.assertEqual(resolved.batch_size, 2)
            self.assertIsNone(resolved.train_limit)
            self.assertTrue(resolved.validation_only)
            self.assertEqual(resolved.architecture, "deeplabv3_plus")
            self.assertTrue(scope["FULL_RUN_CONFIG"].is_file())

    def test_notebook_passes_paired_checkpoint_to_both_single_frame_runs(self):
        notebook = json.loads(Path("notebooks/01_kaggle_training.ipynb").read_text(encoding="utf-8"))
        cell = next("".join(c["source"]) for c in notebook["cells"]
                    if c["cell_type"] == "code" and "SMOKE_OVERRIDES =" in "".join(c["source"]))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cell = cell.replace('/kaggle/working/echo_ef_', str(root / 'echo_ef_').replace('\\', '/'))
            checkpoint = root / "paired.pth"
            scope = {"SMOKE_CONFIG": Path("configs/single_frame_kaggle_smoke.yaml"),
                     "FULL_CONFIG": Path("configs/single_frame_full.yaml"), "DATA_ROOT": root / "data",
                     "SMOKE_OUTPUT": root / "smoke", "FULL_OUTPUT": root / "full", "Path": Path,
                     "PAIRED_INIT_CHECKPOINT": checkpoint}
            exec(compile(cell, "notebook settings", "exec"), scope)
            for name in ("SMOKE_RUN_CONFIG", "FULL_RUN_CONFIG"):
                settings = kaggle_smoke.load_config_settings(scope[name])
                self.assertEqual(settings["paired_init_checkpoint"], str(checkpoint))
                self.assertEqual(settings["training_mode"], "single_frame")

    def test_smoke_forces_validation_only_and_full_requires_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            videos = root / "Videos"
            videos.mkdir(parents=True)
            studies = [("test_first", "TEST"), ("train", "TRAIN"), ("val", "VAL")]
            for name, _ in studies:
                (videos / (name + ".avi")).touch()
            with (root / "FileList.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["FileName", "Split", "EF"])
                writer.writerows((name + ".avi", split, 55) for name, split in studies)
            with (root / "VolumeTracings.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["FileName", "Frame", "X1", "Y1", "X2", "Y2"])
                for name, _ in studies:
                    for frame in (0, 1):
                        writer.writerow([name + ".avi", frame, 1, 1, 5, 5])
            for kind in ("smoke", "full"):
                with self.subTest(kind=kind):
                    command = []
                    def stop_before_training(args, **kwargs):
                        command.extend(args)
                        raise StopBeforeTraining()
                    argv = ["kaggle_smoke", "--data-root", str(root), "--dataset-version", "fixture v1",
                            "--output-dir", str(Path(tmp) / kind)]
                    if kind == "full":
                        # Deliberately use the validation-only profile to check the override.
                        argv += ["--run-kind", "full", "--config", "configs/kaggle_smoke.json"]
                    clean_git = SimpleNamespace(returncode=0, stdout="")
                    with patch.object(sys, "argv", argv), patch.object(kaggle_smoke.subprocess, "run", return_value=clean_git), \
                         patch.object(kaggle_smoke.subprocess, "Popen", side_effect=stop_before_training):
                        with self.assertRaises(StopBeforeTraining):
                            kaggle_smoke.main()
                    self.assertEqual("--validation-only" in command, kind == "smoke")
                    self.assertEqual("--no-validation-only" in command, kind == "full")
                    self.assertEqual(kaggle_smoke.config_from_args(command[3:]).validation_only, kind == "smoke")
                    self.assertEqual(command[1:3], ["-m", "src.train"])


if __name__ == "__main__":
    unittest.main()

