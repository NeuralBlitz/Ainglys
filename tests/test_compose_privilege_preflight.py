import pytest
from scripts.verify_compose import inspect_core_config
from test_compose_preflight import fixture_document

@pytest.mark.parametrize("settings",[
    {"privileged":True},{"cap_add":["SYS_ADMIN"]},{"network_mode":"host"},
    {"pid":"host"},{"ipc":"host"},{"devices":["/dev/sda"]},
    {"device_cgroup_rules":["a *:* rwm"]},
])
def test_unsafe_privilege_settings_rejected(settings):
    doc=fixture_document()
    doc["services"]["api"].update(settings)
    assert inspect_core_config(doc,include_ui=False)
