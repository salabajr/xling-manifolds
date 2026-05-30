"""utils.py — config hashing, run_id, determinism (handoff §3/§11.6/§11.9)."""

from src import utils


def test_config_hash_deterministic_and_sensitive():
    a = {"model": {"name": "x"}, "seed": 0}
    b = {"model": {"name": "x"}, "seed": 0}
    c = {"model": {"name": "y"}, "seed": 0}
    assert utils.config_hash(a) == utils.config_hash(b)
    assert utils.config_hash(a) != utils.config_hash(c)


def test_config_hash_ignores_underscore_keys():
    a = {"seed": 0}
    b = {"seed": 0, "_config_path": "/tmp/whatever.yaml"}
    assert utils.config_hash(a) == utils.config_hash(b)


def test_run_id_shape():
    rid = utils.compute_run_id({"seed": 0})
    assert "_" in rid
    code, chash = rid.split("_", 1)
    assert len(code) > 0 and len(chash) == 12


def test_run_id_changes_with_config():
    r1 = utils.compute_run_id({"seed": 0})
    r2 = utils.compute_run_id({"seed": 1})
    # same code revision, different config -> different run_id
    assert r1.split("_", 1)[0] == r2.split("_", 1)[0]
    assert r1 != r2


def test_canonical_json_stable_order():
    assert utils.canonical_json({"b": 1, "a": 2}) == utils.canonical_json({"a": 2, "b": 1})


def test_set_all_seeds_runs():
    utils.set_all_seeds(0)  # must not raise
