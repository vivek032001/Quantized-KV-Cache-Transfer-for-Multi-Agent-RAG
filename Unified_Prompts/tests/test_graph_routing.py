"""Graph wiring smoke tests — uses monkeypatched agents to avoid loading Llama."""
import pytest


@pytest.fixture
def stub_agents(monkeypatch):
    """Replace agent functions with deterministic stubs."""
    from src.orchestration import graph as g

    monkeypatch.setattr(g, "run_rewriter", lambda q, fb=None: q)
    monkeypatch.setattr(g, "run_retriever", lambda q, docs: (None, {}))
    monkeypatch.setattr(g, "run_evaluator", lambda q, slc, mode, **kw: {"decision": "YES", "raw": "YES ok"})
    monkeypatch.setattr(g, "run_evaluator_text", lambda q, docs, **kw: {"decision": "YES", "raw": "YES ok"})
    monkeypatch.setattr(g, "run_generator", lambda q, docs: f"answer-to-{q}")
    monkeypatch.setattr(g, "rerank_passages", lambda q, c, k=5: c[:k] if c else [])


def test_graph_happy_path(stub_agents):
    from src.orchestration.graph import build_graph
    graph = build_graph()
    state = graph.invoke({
        "question": "Where is the Eiffel Tower?",
        "mode": "text",
        "candidates": ["Paris is in France.", "The Eiffel Tower is in Paris."],
    })
    assert state["answer"].startswith("answer-to-")
    assert state["eval_decision"] == "YES"


def test_graph_reject_then_max_iters(stub_agents, monkeypatch):
    from src.orchestration import graph as g
    monkeypatch.setattr(g, "run_evaluator_text", lambda q, docs, **kw: {"decision": "NO", "raw": "NO bad"})
    from src.orchestration.graph import build_graph
    graph = build_graph()
    state = graph.invoke({
        "question": "Q?",
        "mode": "text",
        "candidates": ["a", "b"],
    })
    # Should fail-soft into generate after MAX_ITERS rewrites
    assert state.get("answer") is not None
    assert state.get("iteration", 0) >= 2
