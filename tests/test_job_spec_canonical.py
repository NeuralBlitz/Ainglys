import pytest
from ai_hub.job_ledger import JobLedger


@pytest.mark.parametrize("spec", [
    {1: "not a string key"},
    {"nested": {1: 2}},
    {"tuple": (1, 2)},
    {"nonfinite": float("inf")},
    {"surrogate": "\ud800"},
])
def test_non_json_or_ambiguous_spec_is_rejected(tmp_path, spec):
    store = JobLedger(str(tmp_path / "jobs.sqlite3"), lambda: 100.0)
    with pytest.raises(ValueError):
        store.submit("owner", spec, request_key="same")
    assert store.list_owned("owner") == []


def test_nested_spec_is_bounded_and_cyclic_values_rejected(tmp_path):
    store = JobLedger(str(tmp_path / "jobs.sqlite3"), lambda: 100.0)
    nested = {}
    for _ in range(34):
        nested = {"nested": nested}
    with pytest.raises(ValueError):
        store.submit("owner", nested)
    cyclic = {}
    cyclic["self"] = cyclic
    with pytest.raises(ValueError):
        store.submit("owner", cyclic)


def test_valid_json_key_order_is_still_idempotent(tmp_path):
    store = JobLedger(str(tmp_path / "jobs.sqlite3"), lambda: 100.0)
    first = store.submit("owner", {"b": [None, True, 1], "a": {"y": 2, "x": 1}},
                         request_key="same")
    retry = store.submit("owner", {"a": {"x": 1, "y": 2}, "b": [None, True, 1]},
                         request_key="same")
    assert retry.id == first.id
