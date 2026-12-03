import pytest
from ai_hub.advanced_viz import TrainingAnimator,AnimationConfig

def test_animation_frames_are_bounded():
    animator=TrainingAnimator(AnimationConfig(max_frames=2))
    animator.add_frame(0,{"loss":1.})
    animator.add_frame(1,{"loss":.5})
    with pytest.raises(ValueError):
        animator.add_frame(2,{"loss":.25})
    assert len(animator.frames)==2

def test_invalid_metric_not_retained():
    animator=TrainingAnimator()
    with pytest.raises(ValueError):
        animator.add_frame(1,{"loss":float("nan")})
    assert animator.frames==[]
