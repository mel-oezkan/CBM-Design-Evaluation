"""The dataset folder checks of ``cbm_eval.data.prepare`` on small fake folders (offline: no downloads)."""

import hashlib
import http.client
import pickle
import re
import shutil
import tarfile
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from cbm_eval.data.prepare import RECIPES, Archive, check, next_step, prepare

# The `cub_root` fixture (conftest.py): 24 images, 2 classes, 4 attributes, 15 parts, 72 CUB70 masks.
CUB = {"images": 24, "classes": 2, "attributes": 4, "parts": 15, "train": 16, "test": 8}
PARTS = {"classes": 2, "masks": 72}


def _img(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(path)


@pytest.fixture
def waterbirds(tmp_path):
    folder = tmp_path / "waterbirds"
    rows = []
    for i in range(12):
        rel = f"{i % 2}/img_{i}.jpg"
        _img(folder / rel)
        rows.append(
            {
                "img_filename": rel,
                "y": i % 2,
                "split": [0, 0, 1, 2][i % 4],
                "place": (i // 2) % 2,
            }
        )
    pd.DataFrame(rows).to_csv(folder / "metadata.csv", index=False)
    return tmp_path, {"images": 12, "train": 6, "val": 3, "test": 3}


@pytest.fixture
def subpopbench_metashift(tmp_path):
    """The folder SubpopBench leaves: ``metadata_metashift.csv`` with paths that start at its ``--data_path``."""
    folder, rows = tmp_path / "metashift", []
    for i in range(8):
        rel = f"MetaShift-Cat-Dog-indoor-outdoor/train/cat/cat(indoor)/{i}.jpg"
        _img(folder / rel)
        rows.append(
            {
                "filename": f"some/data_path/metashift/{rel}",
                "y": i % 2,
                "a": 1,
                "split": [0, 0, 1, 2][i % 4],
            }
        )
    pd.DataFrame(rows).to_csv(folder / "metadata_metashift.csv", index=False)
    return tmp_path, {"images": 8, "train": 4, "val": 2, "test": 2}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("tests must not download")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)


def test_recipes_pin_https_urls_and_sha256():
    for r in RECIPES.values():
        assert r.terms and (r.archives or r.manual), r.name
        for a in r.archives:
            assert a.url.startswith("https://") and re.fullmatch(
                r"[0-9a-f]{64}", a.sha256
            ), r.name


def test_cub_ok_and_loader_runs(cub_root):
    assert check("cub", cub_root.parent, CUB) == []


def test_cub_reports_truncated_file_and_missing_images(cub_root):
    labels = cub_root / "attributes" / "image_attribute_labels.txt"
    labels.write_text("\n".join(labels.read_text().splitlines()[:-5]))
    next((cub_root / "images").rglob("*.jpg")).unlink()
    problems = check("cub", cub_root.parent, CUB)
    assert any(
        "image_attribute_labels.txt has 91 rows, expected 96" in p for p in problems
    )
    assert any("1 of 24 image files are missing" in p for p in problems)


def test_cub_attributes_next_to_folder_as_in_the_archive(cub_root):
    shutil.move(
        cub_root / "attributes" / "attributes.txt", cub_root.parent / "attributes.txt"
    )
    assert check("cub", cub_root.parent, CUB) == []
    (cub_root.parent / "attributes.txt").unlink()
    assert any(
        "attributes.txt not found" in p for p in check("cub", cub_root.parent, CUB)
    )


def test_cub_wrong_split_counts(cub_root):
    assert check("cub", cub_root.parent, {**CUB, "train": 20, "test": 4}) == [
        "train_test_split.txt marks 16 images as train, expected 20",
        "train_test_split.txt marks 8 images as test, expected 4",
    ]


def test_nested_folder_gets_a_hint(cub_root, tmp_path):
    data = tmp_path / "data"
    (data / "CUB_200_2011").mkdir(parents=True)
    shutil.move(cub_root, data / "CUB_200_2011" / "CUB_200_2011")
    [msg] = check("cub", data, CUB)
    assert "nested one level too deep" in msg


def test_cub_parts_ok_and_detects_wrong_layout(cub_root):
    assert check("cub-parts", cub_root.parent, PARTS) == []
    masks = cub_root / "part_segmentations" / "AnnotationMasksPerclass"
    shutil.move(
        masks / "1", masks / "2" / "nested"
    )  # class-1 masks moved into class 2's folder
    problems = check("cub-parts", cub_root.parent, PARTS)
    assert (
        "has 1 class folders, expected 2" in problems[0]
        and "has 36 mask files" in problems[1]
    )
    (masks / "2" / "nested").rename(masks / "001.A_bird")
    assert (
        "one folder per CUB class id" in check("cub-parts", cub_root.parent, PARTS)[0]
    )


def test_cub_parts_masks_must_match_images_of_their_class(cub_root):
    masks = cub_root / "part_segmentations" / "AnnotationMasksPerclass"
    one = next((masks / "1").glob("*_beak.png"))
    one.rename(masks / "2" / one.name)
    assert any(
        "masks match no image of their class" in p
        for p in check("cub-parts", cub_root.parent, PARTS)
    )


def test_cub_koh_split(cub_root):
    folder = cub_root.parent / "CUB_processed" / "class_attr_data_10"
    folder.mkdir(parents=True)
    paths = [
        p.split(maxsplit=1)[1]
        for p in (cub_root / "images.txt").read_text().splitlines()
    ]
    train = [
        p
        for p, t in zip(
            paths, (cub_root / "train_test_split.txt").read_text().splitlines()
        )
        if t.endswith("1")
    ]
    test = [p for p in paths if p not in train]
    for name, rows in [("train", train[4:]), ("val", train[:4]), ("test", test)]:
        with open(folder / f"{name}.pkl", "wb") as f:
            pickle.dump(
                [{"img_path": f"/juice/CUB_200_2011/images/{p}"} for p in rows], f
            )
    sizes = {"train": 12, "val": 4, "test": 8}
    assert check("cub-koh-split", cub_root.parent, sizes) == []
    assert check("cub-koh-split", cub_root.parent, {**sizes, "val": 5}) == [
        f"{folder / 'val.pkl'} has 4 images, expected 5"
    ]


def test_waterbirds_ok_and_problems(waterbirds):
    root, expect = waterbirds
    assert check("waterbirds", root, expect) == []
    meta = pd.read_csv(root / "waterbirds" / "metadata.csv")
    meta.loc[0, "place"] = 2
    meta.to_csv(root / "waterbirds" / "metadata.csv", index=False)
    (root / "waterbirds" / meta.img_filename[1]).unlink()
    problems = check("waterbirds", root, {**expect, "val": 4})
    assert problems == [
        f"{root / 'waterbirds' / 'metadata.csv'} has 3 val rows (split == 1), expected 4",
        f"{root / 'waterbirds' / 'metadata.csv'}: column 'place' has values [2] outside 0/1",
        f"1 of 12 image files are missing under {root / 'waterbirds'}, e.g. {meta.img_filename[1]}",
    ]
    meta.drop(columns="place").to_csv(root / "waterbirds" / "metadata.csv", index=False)
    assert check("waterbirds", root, expect) == [
        f"{root / 'waterbirds' / 'metadata.csv'} lacks the columns ['place']"
    ]


def test_waterbirds_under_its_archive_name_gets_a_hint(waterbirds):
    root, expect = waterbirds
    (root / "waterbirds").rename(root / "waterbird_complete95_forest2water2")
    [msg] = check("waterbirds", root, expect)
    assert "rename waterbird_complete95_forest2water2 to waterbirds" in msg


def test_prepare_refuses_to_overwrite_a_broken_folder(waterbirds):
    root, expect = waterbirds
    (root / "waterbirds" / "0" / "img_0.jpg").unlink()
    problems = prepare(
        "waterbirds", root, expect
    )  # would download if it went past the refusal
    assert (
        "prepare never overwrites it" in problems[0]
        and "image files are missing" in problems[1]
    )


def test_prepare_skips_a_folder_that_passes(waterbirds, capsys):
    root, expect = waterbirds
    assert prepare("waterbirds", root, expect) == []
    assert "already prepared" in capsys.readouterr().out


def test_metashift_converts_subpopbench_metadata(subpopbench_metashift):
    root, expect = subpopbench_metashift
    assert "run the prepare step to convert it" in check("metashift", root, expect)[0]
    assert prepare("metashift", root, expect) == []
    meta = pd.read_csv(root / "metashift" / "metadata.csv")
    assert list(meta.columns) == ["filename", "y", "a", "split"]
    assert (
        meta.filename[0]
        == "MetaShift-Cat-Dog-indoor-outdoor/train/cat/cat(indoor)/0.jpg"
    )


def test_metashift_string_splits_and_manual_steps(subpopbench_metashift):
    root, expect = subpopbench_metashift
    (root / "metashift" / "metadata_metashift.csv").unlink()
    assert prepare("metashift", root, expect)[0].endswith(
        "run the SubpopBench steps first"
    )
    steps = next_step("metashift", root)
    assert "subpopbench/scripts/download.py metashift" in steps
    assert steps.splitlines()[-1].endswith(f"metashift --root {root}")
    rows = [
        {
            "filename": f"MetaShift-Cat-Dog-indoor-outdoor/train/cat/cat(indoor)/{i}.jpg",
            "y": i % 2,
            "a": 1,
            "split": ["train", "train", "val", "test"][i % 4],
        }
        for i in range(8)
    ]
    pd.DataFrame(rows).to_csv(root / "metashift" / "metadata.csv", index=False)
    assert check("metashift", root, expect) == []


def test_prepare_never_overwrites_an_existing_metadata_csv(subpopbench_metashift):
    root, expect = subpopbench_metashift
    mine = root / "metashift" / "metadata.csv"
    mine.write_text("filename,y,a,split\n")  # hand-made, fails the row count
    problems = prepare("metashift", root, expect)
    assert "prepare never overwrites it" in problems[0]
    assert any("has 0 rows, expected 8" in p for p in problems[1:])
    assert mine.read_text() == "filename,y,a,split\n"
    assert f"move {mine} away" in next_step("metashift", root)


def test_check_reports_malformed_files_instead_of_raising(cub_root):
    split = cub_root / "train_test_split.txt"
    split.write_text(split.read_text().rstrip().rsplit(" ", 1)[0] + "\n")  # cut mid-row
    [msg] = check("cub", cub_root.parent, CUB)
    assert "'cub' check fails" in msg and "ValueError" in msg
    (cub_root / "image_class_labels.txt").unlink()
    [msg] = check("cub-parts", cub_root.parent, PARTS)
    assert "'cub-parts' check fails" in msg and "FileNotFoundError" in msg


def test_prepare_reports_a_failed_download(tmp_path, monkeypatch):
    def offline(*a, **k):
        raise urllib.error.URLError("no route to host")

    monkeypatch.setattr(urllib.request, "urlopen", offline)
    [msg] = prepare("waterbirds", tmp_path)
    assert msg.startswith("download or extraction failed: URLError")


def test_next_step_depends_on_the_state(cub_root, tmp_path, monkeypatch):
    empty = tmp_path / "empty"
    assert next_step("waterbirds", empty).endswith(f"waterbirds --root {empty}")
    assert next_step("cub-parts", empty).startswith("fix 'cub' first")
    assert "move" in next_step(
        "cub", cub_root.parent
    )  # exists: never "run prepare" again
    # with 'cub' in place (the fixture's counts), a manual target gets its full steps
    monkeypatch.setitem(RECIPES, "cub", replace(RECIPES["cub"], expect=CUB))
    assert "cl download" in next_step("cub-koh-split", cub_root.parent)


def test_blank_lines_do_not_count_as_rows(cub_root):
    classes = cub_root / "classes.txt"
    classes.write_text(classes.read_text() + "\n\n")
    assert check("cub", cub_root.parent, CUB) == []


def test_cub_parts_extracted_next_to_cub_gets_a_hint(cub_root):
    masks = cub_root / "part_segmentations" / "AnnotationMasksPerclass"
    shutil.move(masks, cub_root / "AnnotationMasksPerclass")
    [msg] = check("cub-parts", cub_root.parent, PARTS)
    assert f"found {cub_root / 'AnnotationMasksPerclass'}: move it to {masks}" in msg


def test_prepare_renames_waterbirds_extracted_under_its_archive_name(waterbirds):
    root, expect = waterbirds
    (root / "waterbirds").rename(root / "waterbird_complete95_forest2water2")
    assert prepare("waterbirds", root, expect) == []  # urlopen refuses: no download
    assert not (root / "waterbird_complete95_forest2water2").exists()


def test_prepare_extracts_a_verified_archive_atomically(waterbirds, monkeypatch):
    root, expect = waterbirds
    name = "waterbird_complete95_forest2water2"
    archive = root / f"{name}.tar.gz"
    with tarfile.open(archive, "w:gz") as t:
        t.add(root / "waterbirds", arcname=name)
    shutil.rmtree(root / "waterbirds")
    stale = root / f".{archive.name}.partial" / name
    stale.mkdir(parents=True)  # left by a cut-off extraction
    sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    a = Archive(
        "https://example.invalid/x", sha, archive.name, rename=(name, "waterbirds")
    )
    monkeypatch.setitem(
        RECIPES, "waterbirds", replace(RECIPES["waterbirds"], archives=(a,))
    )
    assert prepare("waterbirds", root, expect) == []  # reuses the archive: no download
    assert not stale.parent.exists() and not (root / name).exists()


def test_prepare_reports_a_failed_conversion(subpopbench_metashift):
    root, expect = subpopbench_metashift
    (root / "metashift" / "metadata_metashift.csv").write_text(
        "path,y\nx,1\n"
    )  # columns changed upstream
    [msg] = prepare("metashift", root, expect)
    assert msg.startswith("conversion failed: KeyError")


def test_prepare_reports_a_download_cut_off_mid_file(tmp_path, monkeypatch):
    def dropped(*a, **k):
        raise http.client.IncompleteRead(b"partial", 100)  # not an OSError

    monkeypatch.setattr(urllib.request, "urlopen", dropped)
    [msg] = prepare("waterbirds", tmp_path)
    assert msg.startswith("download or extraction failed: IncompleteRead")


def test_a_cut_off_conversion_leaves_no_metadata_csv(
    subpopbench_metashift, monkeypatch
):
    root, expect = subpopbench_metashift

    def cut_off(self, path, **k):
        Path(path).write_text("filename,y")  # half written, then Ctrl-C or a full disk
        raise OSError("No space left on device")

    monkeypatch.setattr(pd.DataFrame, "to_csv", cut_off)
    assert prepare("metashift", root, expect)[0].startswith(
        "conversion failed: OSError"
    )
    assert not any(
        p.name.startswith("metadata.csv") for p in (root / "metashift").iterdir()
    )
