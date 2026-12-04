from mlgate import selector

RULES = selector.load_map("config/test_map.json")


def pick(files=(), old=None, new=None):
    components = selector.changed_components(old or {}, new or {})
    return selector.select_tests(list(files), components, RULES)


def test_driver_bump_reruns_everything():
    assert pick(old={"driver": "550"}, new={"driver": "555"}) == [
        "matmul",
        "transformer",
        "serving",
    ]


def test_jax_bump_skips_serving():
    assert pick(old={"jax": "0.4.30"}, new={"jax": "0.4.31"}) == ["matmul", "transformer"]


def test_firmware_change():
    assert pick(old={"firmware": "a"}, new={"firmware": "b"}) == ["matmul", "serving"]


def test_single_benchmark_file():
    assert pick(files=["mlgate/bench/transformer.py"]) == ["transformer"]


def test_shared_code_runs_all():
    assert pick(files=["mlgate/timing.py"]) == ["matmul", "transformer", "serving"]


def test_docs_only_runs_nothing():
    assert pick(files=["notes.txt"]) == []
