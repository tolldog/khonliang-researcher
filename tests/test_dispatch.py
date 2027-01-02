import pytest

from researcher.pipeline import load_config


@pytest.mark.parametrize("locality", ["cloud", "not_a_locality"])
def test_load_config_rejects_disallowed_dispatch_localities(tmp_path, locality):
    config = tmp_path / "config.yaml"
    config.write_text(f"dispatch:\n  locality_acceptable: [gpu_local, {locality}]\n", encoding="utf-8")
    with pytest.raises(ValueError, match=rf"dispatch\.locality_acceptable does not allow '{locality}'"):
        load_config(str(config))
