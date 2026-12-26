"""Check the Kaggle wrapper's split policy without invoking hosted services."""
import csv
import json
import sys
import tempfile
import unittest
from itertools import product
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
            cases = [(False, True), (True, True), (True, False)]
            for mode, (discard, success) in product(("paired", "two_stage"), cases):
                with self.subTest(mode=mode, discard=discard, success=success):
                    output = Path(tmp) / f"output-{mode}-{discard}-{success}"
                    argv = ["kaggle_smoke", "--data-root", str(root), "--dataset-version", "fixture v1",
                            "--output-dir", str(output)]
                    if discard:
                        argv.append("--discard-model-files")
                    names = ["best_local_unet_echonet.pth", "best_local_unet_echonet_state_dict.pth"]
                    results = ["validation_predictions.csv", "run_summary.txt"]
                    if mode == "two_stage":
                        config = Path(tmp) / "two_stage.json"
                        config.write_text(json.dumps({"training_mode": mode, "ef_method": "simpson"}), encoding="utf-8")
                        argv.extend(["--config", str(config)])
                        names = ["paired/" + name for name in names] + [
                            "single_frame/best_single_frame_local_unet_echonet.pth",
                            "single_frame/best_single_frame_local_unet_echonet_state_dict.pth",
                        ]
                        results = [prefix + name for prefix in ("", "single_frame/", "paired/") for name in results]
                        results.append("all_beats.csv")
                    def run_training(command, **kwargs):
                        for name in names + results:
                            (output / name).parent.mkdir(exist_ok=True)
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
                    for name in results:
                        self.assertTrue((output / name).exists())
                    if success:
                        provenance = json.loads((output / "smoke_provenance.json").read_text(encoding="utf-8"))
                        self.assertEqual(provenance["model_files_retained"], not discard)
                        self.assertCountEqual(provenance["model_files"], names)

    def test_two_stage_direct_preflight_requires_volume_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Videos").mkdir()
            (root / "FileList.csv").write_text("FileName,Split,EF\ntrain.avi,TRAIN,55\n", encoding="utf-8")
            (root / "VolumeTracings.csv").write_text("FileName,Frame,X1,Y1,X2,Y2\n", encoding="utf-8")
            config = root / "config.json"
            argv = ["kaggle_smoke", "--data-root", tmp, "--dataset-version", "fixture v1",
                    "--config", str(config), "--output-dir", str(root / "out")]
            for method in ("direct", "both"):
                config.write_text(json.dumps({"training_mode": "two_stage", "ef_method": method}), encoding="utf-8")
                with self.subTest(method=method), patch.object(sys, "argv", argv):
                    with self.assertRaisesRegex(ValueError, "EDV and ESV"):
                        kaggle_smoke.main()
                    self.assertFalse((root / "out").exists())

    def test_two_stage_notebook_defaults_and_method_selection(self):
        notebook = json.loads(Path("notebooks/01_kaggle_training.ipynb").read_text(encoding="utf-8"))
        code = {c["id"]: "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"}
        for name, cell in code.items():
            compile(cell, name, "exec")
        self.assertIn('TRAINING_MODE = "two_stage"', code["checkout"])
        self.assertIn("RUN_FULL = False", code["checkout"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scope = {"SMOKE_CONFIG": Path("configs/two_stage_kaggle_smoke.json"),
                     "FULL_CONFIG": Path("configs/two_stage_full.json"), "DATA_ROOT": root / "data",
                     "SMOKE_OUTPUT": root / "smoke", "FULL_OUTPUT": root / "full", "Path": Path,
                     "PAIRED_INIT_CHECKPOINT": None, "TRAINING_MODE": "two_stage"}
            settings = code["settings"].replace("/kaggle/working/echo_ef_", (root / "echo_ef_").as_posix())
            for method in ("both", "simpson", "direct"):
                exec(settings.replace('EF_METHOD = "both"', f'EF_METHOD = "{method}"'), scope)
                for key in ("SMOKE_RUN_CONFIG", "FULL_RUN_CONFIG"):
                    resolved = kaggle_smoke.config_from_args(["--config", str(scope[key])])
                    self.assertEqual(resolved.training_mode, "two_stage")
                    self.assertEqual(resolved.ef_method, method)
                    self.assertFalse(resolved.timing_supervision)
                    self.assertIsNone(resolved.paired_init_checkpoint)
                    self.assertEqual(resolved.validation_only, key == "SMOKE_RUN_CONFIG")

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
                     "PAIRED_INIT_CHECKPOINT": None, "TRAINING_MODE": "paired"}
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
                     "PAIRED_INIT_CHECKPOINT": checkpoint, "TRAINING_MODE": "single_frame"}
            exec(compile(cell, "notebook settings", "exec"), scope)
            for name in ("SMOKE_RUN_CONFIG", "FULL_RUN_CONFIG"):
                settings = kaggle_smoke.load_config_settings(scope[name])
                self.assertEqual(settings["paired_init_checkpoint"], str(checkpoint))
                self.assertEqual(settings["training_mode"], "single_frame")

    def test_notebook_timing_supervision_settings(self):
        notebook = json.loads(Path("notebooks/01_kaggle_training.ipynb").read_text(encoding="utf-8"))
        cell = next("".join(c["source"]) for c in notebook["cells"]
                    if c["cell_type"] == "code" and "SMOKE_OVERRIDES =" in "".join(c["source"]))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cell = cell.replace('/kaggle/working/echo_ef_', (root / 'echo_ef_').as_posix())
            cell = cell.replace('TIMING_SUPERVISION = False', 'TIMING_SUPERVISION = True')
            cell = cell.replace('TIMING_WINDOW_FRAMES = 3', 'TIMING_WINDOW_FRAMES = 5')
            cell = cell.replace('TIMING_LOSS_WEIGHT = 1.0', 'TIMING_LOSS_WEIGHT = 0.4')
            for mode in ("single_frame", "two_stage"):
                prefix, ext = ("single_frame_", "yaml") if mode == "single_frame" else ("two_stage_", "json")
                scope = {"SMOKE_CONFIG": Path(f"configs/{prefix}kaggle_smoke.{ext}"),
                         "FULL_CONFIG": Path(f"configs/{prefix}full.{ext}"), "DATA_ROOT": root / "data",
                         "SMOKE_OUTPUT": root / "smoke", "FULL_OUTPUT": root / "full", "Path": Path,
                         "PAIRED_INIT_CHECKPOINT": None, "TRAINING_MODE": mode}
                exec(compile(cell, "notebook settings", "exec"), scope)
                for name in ("SMOKE_RUN_CONFIG", "FULL_RUN_CONFIG"):
                    resolved = kaggle_smoke.config_from_args(["--config", str(scope[name])])
                    self.assertTrue(resolved.timing_supervision)
                    self.assertEqual(resolved.timing_window_frames, 5)
                    self.assertEqual(resolved.timing_loss_weight, 0.4)
            with self.assertRaisesRegex(ValueError, "requires single_frame or two_stage"):
                exec(compile(cell, "notebook settings", "exec"), {"TRAINING_MODE": "paired"})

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

