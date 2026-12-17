"""Per-question adaptive retrieval comparison and claim-level faithfulness report."""
import re

from rag.extract import answer
from rag.faithful import _terms
from rag.router import choose_alpha

from .run_eval import FIXED

CASES = [
    ("correct_accepted", "True claim + correct citation is accepted"),
    ("wrong_number", "A number in the claim is altered (e.g. 75% -> 88%)"),
    ("wrong_source", "Claim is cited to an unrelated passage"),
    ("uncited", "Claim has no citation"),
    ("fake_id", "Citation points to a chunk that was never retrieved"),
    ("negation_flip", "'not' inserted so the meaning reverses  [KNOWN LIMITATION: lexical check]"),
]


def _llm_on() -> bool:
    try:
        from rag.extract import llm
        return bool(llm())
    except Exception:  # package missing: the app falls back to extractive answers
        return False


def _snip(h: dict, n: int = 260) -> str:
    return " ".join(h["text"].split())[:n]


# ---------------------------------------------------------------- ONE question typed by the user
def build_query_report(index, query: str, doc: str | None = None, k: int = 5, history: list[dict] | None = None) -> dict:
    """The three novelties for one question. Different question or documents -> different output."""
    query = (query or "").strip()
    if not query:
        raise ValueError("Type a question first.")
    if not index.chunks:
        raise ValueError("No documents indexed yet. Upload a file first.")
    alpha, why = choose_alpha(query)

    configs = [(f"alpha={a}", a) for a in FIXED] + [("adaptive", alpha)]
    ranked = {name: index.search(query, k=k, alpha=a, doc=doc) for name, a in configs}
    ad_ids = [h["id"] for h in ranked["adaptive"]]
    qterms = _terms(query)

    rows = []
    for name, a in configs:
        hits = ranked[name]
        top = hits[0] if hits else None
        rows.append({
            "config": name, "alpha": a, "top_ids": [h["id"] for h in hits],
            "overlap_with_adaptive": round(len(set(ad_ids) & {h["id"] for h in hits}) / max(1, len(ad_ids)), 2),
            "top1_same_as_adaptive": bool(top and ad_ids and top["id"] == ad_ids[0]),
            "top1_page": top["page"] if top else None,
            "top1_heading": top.get("heading", "") if top else "",
            "top1_query_coverage": round(len(qterms & _terms(top["text"])) / len(qterms), 2) if top and qterms else None,
            "top1_snippet": _snip(top) if top else ""})

    r = answer(index, query, doc=doc, alpha=None, history=history or [])
    f = r.get("faithfulness") or {}
    live = {"method": r.get("method"), "answer": r.get("answer", ""), "error": r.get("error", ""),
            "score": f.get("score"), "label": f.get("label"), "cited_ratio": f.get("cited_ratio"),
            "counts": f.get("counts", {}),
            "claims": [{"text": c["text"][:300], "verdict": c["verdict"], "reason": c["reason"], "coverage": c["coverage"],
                        "page": (c["evidence"] or {}).get("page"),
                        "evidence": (c["evidence"] or {}).get("sentence", "")} for c in f.get("claims", [])]}
    sources = [{"id": h["id"], "doc": h["doc"], "page": h["page"], "heading": h.get("heading", ""), "score": h["score"],
                "keyword_share": h.get("keyword_share"), "snippet": _snip(h, 320)} for h in r.get("sources", [])]

    base, same = next(x for x in rows if x["config"] == "alpha=0.5"), sum(x["top1_same_as_adaptive"] for x in rows[:-1])
    if base["top1_same_as_adaptive"]:
        verdict = (f"For this question the adaptive alpha ({alpha}) and the fixed alpha 0.5 retrieve the same best passage "
                   f"(page {base['top1_page']}); the top-{k} overlap is {base['overlap_with_adaptive']:.0%}.")
    else:
        verdict = (f"Adaptive alpha ({alpha}) changed the best passage compared with fixed 0.5: page "
                   f"{rows[-1]['top1_page']} instead of page {base['top1_page']}; the top-{k} overlap is "
                   f"{base['overlap_with_adaptive']:.0%}.")
    verdict += (f" {same} of the 5 fixed alphas agree with the adaptive top result. "
                "This question has no labelled answer, so no Hit/MRR is claimed.")

    return {"meta": {"query": query, "doc": doc, "k": k,
                     "chunks": sum(1 for c in index.chunks if not doc or c["doc"] == doc),
                     "documents": [d["name"] for d in index.documents()], "embedder": index.embed_name,
                     "vector_store": index.store.kind, "llm": _llm_on()},
            "adaptive_alpha": {"alpha": alpha, "reason": why},
            "retrieval": rows, "sources": sources, "faithfulness": live, "evaluation": {"verdict": verdict},
            "final": {"adaptive_alpha": f"alpha = {alpha} for this question ({why}).",
                      "faithfulness": (f"Answer faithfulness {live['score']:.2f} ({live['label']}), "
                                       f"{live['cited_ratio']:.0%} of claims cite a source." if live["score"] is not None
                                       else "No cited claims to check in this answer."),
                      "evaluation": verdict}}
