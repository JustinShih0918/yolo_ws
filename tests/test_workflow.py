from __future__ import annotations

import json
import shutil
import sys
import unittest
import uuid
from pathlib import Path
from unittest import mock


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
for directory in (
    REPOSITORY_ROOT / "scripts",
    REPOSITORY_ROOT / "scripts" / "dataset",
    REPOSITORY_ROOT / "scripts" / "training",
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import change_data_type as change_data_type_module  # noqa: E402
import test_yolo as test_yolo_module  # noqa: E402
from init_project import initialize_project  # noqa: E402
from mix_dataset import mix_projects  # noqa: E402
from split_dataset import split_project  # noqa: E402
from workflow import project_paths, resolve_weights  # noqa: E402


def write_dummy(path: Path, content: bytes = b"image") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


class WorkflowTest(unittest.TestCase):
    def setUp(self) -> None:
        self.workspace = REPOSITORY_ROOT / "tests" / f".workflow-test-{uuid.uuid4().hex}"
        self.workspace.mkdir()

    def tearDown(self) -> None:
        shutil.rmtree(self.workspace, ignore_errors=True)

    def create_project(self, name: str):
        initialize_project(self.workspace, name, ["pin"])
        return project_paths(self.workspace, name)

    def add_pairs(self, project: str, stems: list[str], image_type: str = "crop") -> None:
        paths = project_paths(self.workspace, project)
        for stem in stems:
            write_dummy(paths.image_folder(image_type) / f"{stem}.png", stem.encode())
            (paths.labels / f"{stem}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    def test_init_is_idempotent_and_rejects_unsafe_names(self) -> None:
        created, wrote_yaml = initialize_project(self.workspace, "pin_a", ["pin"])
        self.assertGreater(created, 0)
        self.assertTrue(wrote_yaml)
        paths = project_paths(self.workspace, "pin_a")
        original = paths.data_yaml.read_text(encoding="utf-8")
        created_again, wrote_again = initialize_project(self.workspace, "pin_a", ["changed"])
        self.assertEqual(created_again, 0)
        self.assertFalse(wrote_again)
        self.assertEqual(paths.data_yaml.read_text(encoding="utf-8"), original)
        with self.assertRaises(ValueError):
            initialize_project(self.workspace, "../escape", ["pin"])

    def test_seeded_split_dry_run_and_execute(self) -> None:
        paths = self.create_project("split_a")
        stems = [f"image_{index:02d}" for index in range(20)]
        self.add_pairs("split_a", stems)
        first = split_project(self.workspace, "split_a", val_ratio=0.2, test_ratio=0.2, seed=7)
        second = split_project(self.workspace, "split_a", val_ratio=0.2, test_ratio=0.2, seed=7)
        self.assertEqual(first, second)
        self.assertFalse(paths.manifest.exists())

        split_project(self.workspace, "split_a", val_ratio=0.2, test_ratio=0.2, seed=7, execute=True)
        manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
        self.assertEqual(manifest["counts"], {"train": 12, "val": 4, "test": 4})
        self.assertEqual(manifest["image_type"], "crop")
        for split, count in manifest["counts"].items():
            self.assertEqual(len(list((paths.dataset / split / "images").iterdir())), count)
            self.assertEqual(len(list((paths.dataset / split / "labels").iterdir())), count)

    def test_split_rejects_missing_labels_by_default(self) -> None:
        paths = self.create_project("missing")
        write_dummy(paths.crop / "one.png")
        with self.assertRaisesRegex(ValueError, "without labels"):
            split_project(self.workspace, "missing")
        split_project(
            self.workspace,
            "missing",
            allow_missing_labels_as_background=True,
            execute=True,
        )
        label = next((paths.dataset / "train" / "labels").iterdir())
        self.assertEqual(label.read_text(encoding="utf-8"), "")

    def test_mix_success_and_collision_failure(self) -> None:
        for project in ("source_a", "source_b", "mixed"):
            self.create_project(project)
        self.add_pairs("source_a", ["a"])
        self.add_pairs("source_b", ["b"])
        for project, stem in (("source_a", "a"), ("source_b", "b")):
            paths = project_paths(self.workspace, project)
            write_dummy(paths.raw / f"{stem}.jpg", stem.encode())
            write_dummy(paths.crop_enhance / f"{stem}.png", stem.encode() + b"e")

        counts = mix_projects(self.workspace, "mixed", ["source_a", "source_b"])
        self.assertEqual(counts, {"raw": 2, "crop": 2, "crop_enhance": 2, "labels": 2})
        self.assertFalse(any(project_paths(self.workspace, "mixed").crop.iterdir()))
        mix_projects(self.workspace, "mixed", ["source_a", "source_b"], execute=True)
        self.assertEqual(len(list(project_paths(self.workspace, "mixed").crop.iterdir())), 2)

        self.create_project("collision_a")
        self.create_project("collision_b")
        self.create_project("collision_dest")
        self.add_pairs("collision_a", ["same"])
        self.add_pairs("collision_b", ["same"])
        with self.assertRaisesRegex(ValueError, "collision"):
            mix_projects(self.workspace, "collision_dest", ["collision_a", "collision_b"])

        initialize_project(self.workspace, "other_class", ["other"])
        self.create_project("class_dest")
        with self.assertRaisesRegex(ValueError, "Class names differ"):
            mix_projects(self.workspace, "class_dest", ["source_a", "other_class"])

    def test_mix_uses_seeded_per_source_ratios(self) -> None:
        for project in ("ratio_a", "ratio_b", "ratio_mix"):
            self.create_project(project)
        for project, prefix in (("ratio_a", "a"), ("ratio_b", "b")):
            stems = [f"{prefix}_{index:02d}" for index in range(10)]
            self.add_pairs(project, stems)
            paths = project_paths(self.workspace, project)
            for stem in stems:
                write_dummy(paths.raw / f"{stem}.jpg", stem.encode())
                write_dummy(paths.crop_enhance / f"{stem}.png", stem.encode() + b"e")

        first = mix_projects(
            self.workspace,
            "ratio_mix",
            ["ratio_a", "ratio_b"],
            ratios=[0.1, 0.2],
            seed=7,
        )
        second = mix_projects(
            self.workspace,
            "ratio_mix",
            ["ratio_a", "ratio_b"],
            ratios=[0.1, 0.2],
            seed=7,
        )
        self.assertEqual(first, second)
        self.assertEqual(first, {"raw": 3, "crop": 3, "crop_enhance": 3, "labels": 3})

        mix_projects(
            self.workspace,
            "ratio_mix",
            ["ratio_a", "ratio_b"],
            execute=True,
            ratios=[0.1, 0.2],
            seed=7,
        )
        paths = project_paths(self.workspace, "ratio_mix")
        expected_stems = {path.stem for path in paths.crop.iterdir()}
        self.assertEqual(len([stem for stem in expected_stems if stem.startswith("a_")]), 1)
        self.assertEqual(len([stem for stem in expected_stems if stem.startswith("b_")]), 2)
        for folder in (paths.raw, paths.crop_enhance, paths.labels):
            self.assertEqual({path.stem for path in folder.iterdir()}, expected_stems)

    def test_mix_rejects_invalid_source_ratios(self) -> None:
        for project in ("ratio_source_a", "ratio_source_b", "ratio_destination"):
            self.create_project(project)
        with self.assertRaisesRegex(ValueError, "one ratio for each"):
            mix_projects(
                self.workspace,
                "ratio_destination",
                ["ratio_source_a", "ratio_source_b"],
                ratios=[0.1],
            )
        with self.assertRaisesRegex(ValueError, "between 0.0 and 1.0"):
            mix_projects(
                self.workspace,
                "ratio_destination",
                ["ratio_source_a", "ratio_source_b"],
                ratios=[0.1, 1.1],
            )

    def test_change_type_preserves_split_and_labels(self) -> None:
        paths = self.create_project("types")
        stems = [f"stem_{index}" for index in range(10)]
        self.add_pairs("types", stems)
        for stem in stems:
            write_dummy(paths.crop_enhance / f"{stem}.png", b"enhanced-" + stem.encode())
        split_project(self.workspace, "types", val_ratio=0.2, test_ratio=0.2, execute=True)
        before_labels = {
            path.relative_to(paths.dataset): path.read_bytes()
            for path in paths.dataset.rglob("*.txt")
        }
        def mismatched_size(path: Path) -> tuple[int, int]:
            return (200, 200) if "crop_enhance" in path.parts else (180, 180)

        with mock.patch.object(change_data_type_module, "image_size", side_effect=mismatched_size):
            with self.assertRaisesRegex(ValueError, "dimensions differ"):
                change_data_type_module.change_data_type(self.workspace, "types", "crop_enhance")
        with mock.patch.object(change_data_type_module, "image_size", return_value=(180, 180)):
            change_data_type_module.change_data_type(self.workspace, "types", "crop_enhance", execute=True)
        after = json.loads(paths.manifest.read_text(encoding="utf-8"))
        self.assertEqual(after["image_type"], "crop_enhance")
        after_labels = {
            path.relative_to(paths.dataset): path.read_bytes()
            for path in paths.dataset.rglob("*.txt")
        }
        self.assertEqual(before_labels, after_labels)
        for image in paths.dataset.glob("*/images/*.png"):
            self.assertTrue(image.read_bytes().startswith(b"enhanced-"))

    def test_cross_project_staging_and_weight_resolution(self) -> None:
        model_paths = self.create_project("model")
        for target in ("target_a", "target_b"):
            self.create_project(target)
            self.add_pairs(target, ["same"])
        staging = self.workspace / "cross-staging"
        staging.mkdir()
        yaml_path, count = test_yolo_module.stage_cross_project_data(
            self.workspace,
            "model",
            ["target_a", "target_b"],
            "crop",
            staging,
        )
        self.assertEqual(count, 2)
        self.assertTrue(yaml_path.is_file())
        names = sorted(path.name for path in (staging / "images").iterdir())
        self.assertEqual(names, ["target_a__same.png", "target_b__same.png"])

        weights = model_paths.runs / "train" / "run_a" / "weights" / "best.pt"
        write_dummy(weights, b"weights")
        self.assertEqual(resolve_weights(model_paths, "run_a", None), weights.resolve())


if __name__ == "__main__":
    unittest.main()
