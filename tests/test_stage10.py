from app.graph import build_graph

def test_hybrid_graph_compiles():
    assert build_graph() is not None
