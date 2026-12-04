"""Cache writes are atomic (#91): a write cut off mid-way leaves no file at the cache path, so the next
run recomputes instead of crashing on a truncated file."""

from __future__ import annotations

import pytest
import torch

from cbm_eval.backbones.toy import ToyBackbone
from cbm_eval.data.features import load_features
from cbm_eval.data.synthetic import SyntheticDataset
from cbm_eval.utils import JsonCache, atomic_save


class _Killed(Exception):
    pass


def test_a_cut_off_feature_write_leaves_nothing_and_the_next_run_extracts_again(
    tmp_path, monkeypatch
):
    ds, bb = SyntheticDataset(sizes={"train": 20, "val": 10, "test": 10}), ToyBackbone()

    def killed(
        obj, f, *a, **kw
    ):  # write half a file, then die, as a container killed at its timeout
        with open(f, "wb") as fh:
            fh.write(b"PK\x03\x04 truncated")
        raise _Killed

    monkeypatch.setattr(torch, "save", killed)
    with pytest.raises(_Killed):
        load_features(ds, bb, "train", tmp_path)
    monkeypatch.undo()
    assert not list(tmp_path.rglob("*.pt")) and not list(tmp_path.rglob("*.partial"))
    first = load_features(ds, bb, "train", tmp_path)
    again = load_features(ds, bb, "train", tmp_path)  # a cache hit now
    assert torch.equal(first.features, again.features)


def test_atomic_save_replaces_an_existing_file_whole(tmp_path):
    path = tmp_path / "x.pt"
    atomic_save({"a": 1}, path)
    atomic_save({"a": 2}, path)
    assert torch.load(path) == {"a": 2} and [p.name for p in tmp_path.iterdir()] == [
        "x.pt"
    ]


def test_json_cache_writes_atomically(tmp_path, monkeypatch):
    cache = JsonCache(tmp_path)
    cache.set("k", [1, 2])

    def killed(self, text):  # half the JSON reaches the disk, then the process dies
        self.write_bytes(text[: len(text) // 2].encode())
        raise _Killed

    monkeypatch.setattr("pathlib.Path.write_text", killed)
    with pytest.raises(_Killed):
        cache.set("k", [3])
    monkeypatch.undo()
    assert cache.get("k") == [1, 2] and len(list(tmp_path.iterdir())) == 1
