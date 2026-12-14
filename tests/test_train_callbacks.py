"""End-to-end test of EpochEXCallback with a stub model (no GPU, no download).

Motivation (findings-v2 E17): the callback had never executed in v2 and it is
the path that runs at every epoch boundary of a 3.5 h training run — a crash
there would waste the whole run. This exercises: sample loading + size
assert, db-path resolution, generation with stopping criteria, EX scoring
against a real SQLite database, history merge on resume, adapter checkpoint
save, and eval_history.json writing.

The model/tokenizer are stubs; only the callback's own logic is under test.
"""
import json
import os
import sqlite3
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

torch = pytest.importorskip("torch")
import config as cfg  # noqa: E402
from train_callbacks import EpochEXCallback, build_sample, build_db_map  # noqa: E402


# --------------------------------------------------------------------------
# stubs
# --------------------------------------------------------------------------

class _Batch(dict):
    """Minimal BatchEncoding look-alike: supports ['input_ids'] and .to(dev)."""

    def to(self, device):
        return self


class StubTokenizer:
    pad_token_id = 0
    eos_token_id = 2
    padding_side = "right"

    def __call__(self, text, return_tensors=None, truncation=True, max_length=None):
        return _Batch({"input_ids": torch.tensor([[1, 2, 3]])})

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 50 + 3 for c in text][:3] or [3]

    def decode(self, ids, skip_special_tokens=True):
        return "SELECT 1"

    def save_pretrained(self, path):
        os.makedirs(path, exist_ok=True)
        Path(path, "tokenizer_stub.json").write_text("{}")


class StubModel:
    """Returns a fixed 'SELECT 1' continuation."""

    device = torch.device("cpu")
    training = True
    saved_to = None
    generate_kwargs = None

    def eval(self):
        self.was_eval = True
        return self

    def train(self):
        self.was_train = True
        return self

    def save_pretrained(self, path):
        os.makedirs(path, exist_ok=True)
        Path(path, "adapter_config.json").write_text("{}")
        Type = type(self)
        Type.saved_to = path

    def generate(self, **kwargs):
        Type = type(self)
        Type.generate_kwargs = kwargs
        return torch.tensor([[1, 2, 3, 9, 10]])


class StubState:
    epoch = 2.0
    global_step = 1400


# --------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------

@pytest.fixture()
def workspace(tmp_path):
    """data dir with a locked 100-sample + spider db dir + one sqlite db."""
    data = tmp_path / "data"
    data.mkdir()
    spider = tmp_path / "spider" / "database" / "shop"
    spider.mkdir(parents=True)
    db_file = spider / "shop.sqlite"
    conn = sqlite3.connect(db_file)
    conn.execute("CREATE TABLE t (id INTEGER)")
    conn.execute("INSERT INTO t VALUES (1)")
    conn.commit()
    conn.close()

    sample = []
    for i in range(cfg.VAL_SAMPLE_SIZE):
        sample.append({"prompt": f"Q{i}", "gold_sql": "SELECT 1",
                       "db_id": "shop", "db_path": "/nonexistent/stale.sqlite"})
    with open(data / "val_sample_100.jsonl", "w") as f:
        for row in sample:
            f.write(json.dumps(row) + "\n")
    return data, tmp_path / "spider" / "database"


# --------------------------------------------------------------------------
# tests
# --------------------------------------------------------------------------

def test_build_sample_asserts_locked_size(tmp_path):
    data = tmp_path / "d"
    data.mkdir()
    (data / "val_sample_100.jsonl").write_text(
        "\n".join(json.dumps({"prompt": "p"}) for _ in range(5)))
    with pytest.raises(RuntimeError, match="must have 100"):
        build_sample(str(data))


def test_build_db_map_finds_sqlite(workspace):
    _, dbdir = workspace
    m = build_db_map(str(dbdir))
    assert "shop" in m and os.path.exists(m["shop"])


def test_callback_scores_and_writes_artifacts(workspace):
    data, dbdir = workspace
    sample = build_sample(str(data))
    out = Path(data) / "run"
    out.mkdir()

    cb = EpochEXCallback(tokenizer=StubTokenizer(), sample=sample,
                         db_map=build_db_map(str(dbdir)), output_dir=str(out),
                         sample_meta={"sample_seed": 42})
    model = StubModel()
    cb.on_epoch_end(args=None, state=StubState(), control=None, model=model,
                    tokenizer=StubTokenizer())

    hist = json.loads((out / "eval_history.json").read_text())
    assert len(hist) == 1
    e = hist[0]
    assert e["epoch"] == 2
    # stale baked-in db_path is ignored in favour of the live map -> EX scored
    assert e["val_ex"] == 100.0
    assert e["db_missing"] == 0
    assert e["scored"] == cfg.VAL_SAMPLE_SIZE
    assert e["sample_seed"] == 42
    # completion checkpoint written with both adapter + tokenizer
    ckpt = out / "checkpoint_epoch2"
    assert (ckpt / "adapter_config.json").exists()
    assert (ckpt / "tokenizer_stub.json").exists()
    # generation used the shared stopping criteria
    assert "stopping_criteria" in StubModel.generate_kwargs


def test_callback_restores_padding_side(workspace):
    data, dbdir = workspace
    tok = StubTokenizer()
    tok.padding_side = "right"
    cb = EpochEXCallback(tokenizer=tok, sample=build_sample(str(data)),
                         db_map=build_db_map(str(dbdir)),
                         output_dir=str(Path(data) / "r2"))
    os.makedirs(Path(data) / "r2", exist_ok=True)
    cb.on_epoch_end(args=None, state=StubState(), control=None,
                    model=StubModel(), tokenizer=tok)
    assert tok.padding_side == "right"      # E17 B1: no leak into training


def test_history_merges_across_resume(workspace):
    data, dbdir = workspace
    out = Path(data) / "r3"
    out.mkdir()
    (out / "eval_history.json").write_text(json.dumps([{"epoch": 1, "val_ex": 20.0}]))

    cb = EpochEXCallback(tokenizer=StubTokenizer(), sample=build_sample(str(data)),
                         db_map=build_db_map(str(dbdir)), output_dir=str(out))
    cb.on_epoch_end(args=None, state=StubState(), control=None,
                    model=StubModel(), tokenizer=StubTokenizer())
    hist = json.loads((out / "eval_history.json").read_text())
    epochs = [h["epoch"] for h in hist]
    assert epochs == [1, 2], "pre-resume epoch preserved, new epoch appended"


class TestEpochSavePrecedesScoring:
    """E69: a kill during the ~19 min epoch eval must not lose the adapter.

    r32's epoch-2 score and adapter were both lost when the runtime was stopped
    mid-evaluation, because the callback saved the adapter only after scoring.
    """

    def _cb(self, tmp_path, val_fn):
        from train_callbacks import EpochEXCallback
        cb = EpochEXCallback(tokenizer=_Tok(), sample=[], db_map={},
                             output_dir=str(tmp_path))
        cb._val_ex = val_fn
        return cb

    def test_adapter_saved_even_when_evaluation_raises(self, tmp_path):
        import pytest as _pytest
        cb = self._cb(tmp_path, lambda m: (_ for _ in ()).throw(RuntimeError("boom")))
        class State:
            epoch = 2.0
            global_step = 1400
        with _pytest.raises(RuntimeError):
            cb.on_epoch_end(None, State(), None, model=_Model(), tokenizer=_Tok())
        assert (tmp_path / "checkpoint_epoch2" / "adapter_model.safetensors").exists()
        assert not (tmp_path / "eval_history.json").exists()

    def test_history_written_after_successful_eval(self, tmp_path):
        cb = self._cb(tmp_path, lambda m: (42.0, {"timeouts": 0,
                                                  "db_missing": 0, "scored": 100}))
        class State:
            epoch = 1.0
            global_step = 700
        cb.on_epoch_end(None, State(), None, model=_Model(), tokenizer=_Tok())
        hist = json.loads((tmp_path / "eval_history.json").read_text())
        assert hist[0]["val_ex"] == 42.0
        assert (tmp_path / "checkpoint_epoch1" / "adapter_model.safetensors").exists()


class _Model:
    def save_pretrained(self, path):
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "adapter_model.safetensors"), "wb") as f:
            f.write(b"w")


class _Tok:
    def save_pretrained(self, path):
        pass
