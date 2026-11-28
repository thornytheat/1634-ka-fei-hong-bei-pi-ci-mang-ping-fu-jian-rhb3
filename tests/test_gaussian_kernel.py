from math import isfinite


def test_cupping_scale_shrinkage_leaves_finite_variances(learning):
    *_, model = learning
    state = model.state
    assert set(state["sensory_density"]) == {0, 1}
    for _, component, prior in state["sensory_density"].values():
        assert all(v >= f > 0 for v, f in zip(component, state["variance_floor"]))
        assert isfinite(prior)
