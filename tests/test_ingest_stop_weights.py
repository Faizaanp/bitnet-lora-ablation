"""Tests for tools/ingest_stop_weights.py (E90)."""
import importlib.util
import io
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location(
        "ingest_stop_weights", REPO / "tools" / "ingest_stop_weights.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _add(tar, name, data=b"{}"):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def test_extracts_only_run_entries_and_keeps_existing(tmp_path):
    mod = load()
    bundle = tmp_path / "all_weights.tgz"
    with tarfile.open(bundle, "w:gz") as t:
        _add(t, "bitnet_x/checkpoint-100/trainer_state.json", b"a")
        _add(t, "qwen_4bit_seed42/checkpoint_1400/optimizer.pt", b"o")
        _add(t, "not_a_run/secret.txt", b"n")
        _add(t, "../escape.txt", b"e")
    root = tmp_path / "_weights"
    runs, members = mod.ingest(bundle, root)
    assert runs == 2 and members == 2
    assert (root / "bitnet_x/checkpoint-100/trainer_state.json").read_bytes() == b"a"
    assert (root / "qwen_4bit_seed42/checkpoint_1400/optimizer.pt").read_bytes() == b"o"
    assert not (root / "not_a_run").exists()
    assert not (tmp_path / "escape.txt").exists()


def test_existing_files_survive_when_bundle_lacks_them(tmp_path):
    mod = load()
    root = tmp_path / "_weights"
    keep = root / "bitnet_x/checkpoint-900/optimizer.pt"
    keep.parent.mkdir(parents=True)
    keep.write_bytes(b"old")
    bundle = tmp_path / "w.tgz"
    with tarfile.open(bundle, "w:gz") as t:
        _add(t, "bitnet_x/checkpoint-1000/trainer_state.json", b"new")
    mod.ingest(bundle, root)
    assert keep.read_bytes() == b"old"          # no deletion of newer local files
    assert (root / "bitnet_x/checkpoint-1000/trainer_state.json").exists()
