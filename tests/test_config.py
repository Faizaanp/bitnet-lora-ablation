"""config.py v2 constants must exist and be sane."""
import config


def test_seed_list():
    assert config.SEEDS == [42, 123, 456]
    assert config.DEFAULT_SEED in config.SEEDS


def test_eval_sample_constants():
    assert config.VAL_SAMPLE_SIZE == 100
    assert config.VAL_SAMPLE_SEED == 42  # fixed forever — spec §5.1


def test_v2_metrics_fields():
    for field in ("engine", "energy_j_per_prompt", "adapter_format",
                  "checkpoint_epoch", "val_ex_history"):
        assert field in config.V2_METRICS_FIELDS


def test_full_dev_size_constant():
    assert config.FULL_DEV_SIZE == 1034  # Spider official dev; verify at prep time
