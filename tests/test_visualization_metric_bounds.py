import pytest
from ai_hub.visualization import MetricsVisualizer,DashboardConfig

def test_history_respects_point_capacity():
    visualizer=MetricsVisualizer(DashboardConfig(max_points=2))
    for step in range(5):
        visualizer.add_metric("run","loss",0.5,step)
    assert [p["step"] for p in visualizer.history["run"]]==[3,4]

@pytest.mark.parametrize("value,step", [(float("nan"),1),(1,-1),(float("inf"),0)])
def test_invalid_metric_rejected(value,step):
    visualizer=MetricsVisualizer()
    with pytest.raises(ValueError):
        visualizer.add_metric("run","loss",value,step)
    assert visualizer.history=={}
