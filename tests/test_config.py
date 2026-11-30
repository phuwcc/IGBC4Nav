from dataclasses import replace

import pytest

from clarify_nav.config import PolicyParams, config_hash, load_config


def test_load_default():
    cfg = load_config()
    assert cfg.executor.kind == "fake"
    assert cfg.policy.max_turns == 2
    assert cfg.attributes == ("type", "floor", "area", "landmark")


def test_hash_changes_with_params():
    cfg = load_config()
    assert config_hash(cfg) == config_hash(load_config())
    assert config_hash(cfg) != config_hash(replace(cfg, policy=replace(cfg.policy, tau=0.9)))


def test_eps_must_be_positive():
    with pytest.raises(ValueError):
        PolicyParams(eps=0.0)


def test_executor_profiles_differ_only_in_config():
    sim = load_config(executor_path="config/executor_sim.yaml").executor
    real = load_config(executor_path="config/executor_real.yaml").executor
    assert sim.kind == "sim" and real.kind == "real"
    assert sim.use_sim_time and not real.use_sim_time
