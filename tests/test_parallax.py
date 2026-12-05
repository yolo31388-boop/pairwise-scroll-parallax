import pytest
import web.parallax as mod

CASES = [
    ("plx_bound_offset", (1,)),
    ("plx_same_frame", (1,)),
    ("plx_sticky_once", (1,)),
    ("plx_anchor_compensate", (1,)),
    ("plx_perf_fallback", (1,)),
    ("plx_composite_layer", (1,)),
    ("load_parallax", (1,)),
    ("build_parallax", (1,)),
    ("render_parallax", (1,)),
    ("validate_parallax", (1,)),
    ("metrics_parallax", (1,)),
    ("audit_parallax", (1,)),
    ("fallback_parallax", (1,)),
    ("determinism_parallax", (1,)),
    ("replay_parallax", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
