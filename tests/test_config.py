from pathlib import Path

import pytest

from pixelq.config import Config

CONFIGS = sorted((Path(__file__).resolve().parents[1] / "configs").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_configs_load(path):
    assert Config.from_yaml(path).total_steps > 0


def test_unknown_key(tmp_path):
    (tmp_path / "x.yaml").write_text("gama: 0.9\n")
    with pytest.raises(ValueError):
        Config.from_yaml(tmp_path / "x.yaml")
