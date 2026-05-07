"""LangGraph state machine: rewrite -> retrieve -> evaluate -> {generate, rewrite}.

Nodes mutate `s` and return `s` (consistent style; never return None or a
partial dict — LangGraph would silently drop keys).
"""
from langgraph.graph import END, StateGraph

from src.agents.evaluator import run_evaluator, run_evaluator_text
from src.agents.generator import run_generator
from src.agents.query_rewriter import run_rewriter
from src.agents.retriever import run_retriever
from src.orchestration.state import AgentState
from src.retrieval.retriever_fn import rerank_passages

MAX_ITERS = 2  # Allow for repair loops
TOP_K = 20      # High pressure retrieval as requested


def node_rewrite(s: AgentState) -> AgentState:
    s["rewritten_query"] = run_rewriter(s["question"], s.get("eval_raw"))
    s["iteration"] = s.get("iteration", 0) + 1
    return s


def node_retrieve(s: AgentState) -> AgentState:
    candidates = s.get("candidates")
    # Use k from state if provided, else fallback to global TOP_K
    k = s.get("k", TOP_K)
    if candidates:
        # HotpotQA distractor: 10 pre-supplied, rerank to top-k
        s["docs"] = rerank_passages(s["rewritten_query"], candidates, k=k)
    else:
        # Fallback: dense retrieval over a prebuilt index
        from src.retrieval.retriever_fn import dense_topk
        s["docs"] = dense_topk(s["rewritten_query"], k=TOP_K)

    if s["mode"] in {"fp16", "int4"}:
        slice_, meta = run_retriever(s["rewritten_query"], s["docs"])
        s["doc_slice"] = slice_
        s["doc_start"] = meta.get("doc_start", 0)
    else:
        s["doc_slice"] = None
    return s


def node_evaluate(s: AgentState) -> AgentState:
    mode = s.get("mode", "text")
    if mode == "text":
        r = run_evaluator_text(s["rewritten_query"], s["docs"])
    else:
        r = run_evaluator(s["rewritten_query"], s["doc_slice"], mode=mode, old_offset=s.get("doc_start", 0))
    s["eval_decision"] = r["decision"]
    s["eval_raw"] = r["raw"]
    return s


def route_after_eval(s: AgentState) -> str:
    max_iters = s.get("max_iters", MAX_ITERS)
    if s["eval_decision"] == "YES":
        return "generate"
    if s.get("iteration", 0) >= max_iters:
        return "generate"   # fail-soft: generate from whatever docs we have
    return "rewrite"


def node_generate(s: AgentState) -> AgentState:
    s["answer"] = run_generator(s["question"], s["docs"])
    return s


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("rewrite", node_rewrite)
    g.add_node("retrieve", node_retrieve)
    g.add_node("evaluate", node_evaluate)
    g.add_node("generate", node_generate)
    g.set_entry_point("rewrite")
    g.add_edge("rewrite", "retrieve")
    g.add_edge("retrieve", "evaluate")
    g.add_conditional_edges(
        "evaluate",
        route_after_eval,
        {"generate": "generate", "rewrite": "rewrite"},
    )
    g.add_edge("generate", END)
    return g.compile()
