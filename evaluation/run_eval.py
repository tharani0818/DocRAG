"""Retrieval metrics: fixed alpha vs adaptive alpha vs an oracle.

A question is a hit when a retrieved chunk (from the expected document) contains the expected phrase, so labels
survive re-chunking. Metrics: Hit@1/3/k and MRR@k. "oracle" picks the best fixed alpha separately for each question.
"""
from rag.index import HybridIndex
from rag.router import choose_alpha

FIXED = [0.0, 0.25, 0.5, 0.75, 1.0]


def is_relevant(hit: dict, q: dict) -> bool:
    if q.get("doc") and hit["doc"] != q["doc"]:
        return False
    flat = " ".join(hit["text"].split()).lower()  # PDF text wraps lines: compare on unwrapped text
    needles = q["contains"] if isinstance(q["contains"], list) else [q["contains"]]
    return any(" ".join(n.split()).lower() in flat for n in needles)


def first_rank(hits: list[dict], q: dict) -> int | None:
    for i, h in enumerate(hits, 1):
        if is_relevant(h, q):
            return i
    return None


def metrics(ranks: list[int | None], k: int) -> dict:
    n = len(ranks) or 1
    return {"n": len(ranks),
            "hit@1": sum(1 for r in ranks if r == 1) / n,
            "hit@3": sum(1 for r in ranks if r and r <= 3) / n,
            f"hit@{k}": sum(1 for r in ranks if r and r <= k) / n,
            f"mrr@{k}": sum(1 / r for r in ranks if r) / n}


def evaluate(ix: HybridIndex, qa: list[dict], k: int = 5) -> dict:
    """Return {config: {"ranks": [...], "alphas": [...]}} for every fixed alpha, 'adaptive' and 'oracle'."""
    res: dict[str, dict] = {}
    for a in FIXED + ["adaptive"]:
        ranks, alphas = [], []
        for q in qa:
            alpha = choose_alpha(q["question"])[0] if a == "adaptive" else a
            ranks.append(first_rank(ix.search(q["question"], k=k, alpha=alpha), q))
            alphas.append(alpha)
        res["adaptive" if a == "adaptive" else f"alpha={a}"] = {"ranks": ranks, "alphas": alphas}
    fixed = [res[f"alpha={a}"]["ranks"] for a in FIXED]
    res["oracle"] = {"ranks": [min((r[i] for r in fixed if r[i]), default=None) for i in range(len(qa))], "alphas": []}
    return res


def table(res: dict, qa: list[dict], k: int) -> list[dict]:
    rows = []
    for name, r in res.items():
        for scope in ["all"] + sorted({q["type"] for q in qa if q.get("type")}):
            idx = [i for i, q in enumerate(qa) if scope == "all" or q.get("type") == scope]
            rows.append({"config": name, "questions": scope, **metrics([r["ranks"][i] for i in idx], k)})
    return rows
