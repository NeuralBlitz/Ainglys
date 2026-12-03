import pytest
from ai_hub.integration import ResearchIntegration,IntegrationConfig

def test_composition_history_does_not_claim_unexecuted_algorithms(tmp_path):
    hub=ResearchIntegration(IntegrationConfig(adag_enabled=False,anas_enabled=False,acml_enabled=False,output_dir=str(tmp_path)))
    hub.compose_architecture_pipeline(2,2)
    record=hub.history[-1]
    assert record["full_nas_executed"] is False
    assert record["meta_learning_executed"] is False
    assert record["available_components"]==[]
    assert record["implementation_status"]=="prototype_not_scientifically_verified"
    with pytest.raises(ValueError):
        hub.compose_architecture_pipeline(0,2)
