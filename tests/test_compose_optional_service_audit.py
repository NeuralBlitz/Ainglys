from scripts.verify_compose import inspect_core_config
from test_compose_preflight import fixture_document

def test_present_optional_ui_is_always_audited():
    doc=fixture_document()
    doc["services"]["ui"]["ports"][0]["host_ip"]="0.0.0.0"
    assert "loopback-only" in " ".join(inspect_core_config(doc,include_ui=False))

def test_absent_optional_ui_is_allowed():
    doc=fixture_document()
    del doc["services"]["ui"]
    assert inspect_core_config(doc,include_ui=False)==[]
