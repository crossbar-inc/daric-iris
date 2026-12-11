"""Widest-path search for the validation graph (r3 §9.7): bounded length, deterministic ties."""

from iris_core.validation import EdgeResult, widest_paths


def _edges(spec):
    out = {}
    for u, v, w in spec:
        e = EdgeResult(u, v, (0.0, 0.0), [])
        e.passed, e.weight = True, w
        out[(u, v)] = e
    return out


def test_path_length_never_exceeds_the_bound():
    # chain 0-1-2-3-4-5 with high weights, plus nothing else: node 5 needs 5 edges
    edges = _edges([(0, 1, 50), (1, 2, 50), (2, 3, 50), (3, 4, 50), (4, 5, 50)])
    p = widest_paths(0, [0, 1, 2, 3, 4, 5], edges, max_edges=4)
    assert p[4] == [4, 3, 2, 1, 0] and p[5] is None


def test_widest_beats_shortest_then_fewer_edges_breaks_ties():
    edges = _edges([(0, 3, 7), (0, 1, 40), (1, 3, 40), (0, 2, 40), (2, 3, 40)])
    p = widest_paths(0, [0, 1, 2, 3], edges, max_edges=4)
    assert p[3] == [3, 1, 0]  # bottleneck 40 beats the direct edge (7); 1 < 2 breaks the tie deterministically
    edges = _edges([(0, 3, 40), (0, 1, 40), (1, 3, 40)])
    assert widest_paths(0, [0, 1, 3], edges, 4)[3] == [3, 0]  # equal bottleneck -> fewer edges


def test_failed_edges_are_not_used():
    edges = _edges([(0, 1, 30)])
    bad = EdgeResult(1, 2, (0.0, 0.0), [])
    bad.passed, bad.weight = False, 99
    edges[(1, 2)] = bad
    assert widest_paths(0, [0, 1, 2], edges, 4)[2] is None
