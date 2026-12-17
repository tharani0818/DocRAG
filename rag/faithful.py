"""Faithfulness check for cited answers.

verify_citations() only proves that a cited id exists among the retrieved chunks. This module goes one step
further: for every claim (sentence) in the answer it looks inside the *cited* chunks and asks whether they really
support it. It is deterministic and works offline.

Per-claim verdicts
  supported         claim words (and every number) are found together in one passage of a cited chunk
  partial           some of the claim is found, not all
  unsupported       little overlap, or a number in the claim does not appear in the cited text
  invalid_citation  the cited id was not among the retrieved chunks
  uncited           the claim has no citation
  uncheckable       the claim has no meaningful words to compare
"""
import re

from .index import tokenize

CITE = re.compile(r"\[([0-9a-f]{10})\]", re.I)
# LLMs write citations in many shapes: "[ d577ae01f6 ]", "[id: d577ae01f6]", "[a1b2c3d4e5, f6a7b8c9d0]", "(d577ae01f6)"
# also accepts full-width / CJK brackets (\u3010 \u3011 \uff3b \uff3d \uff08 \uff09) that some LLMs emit, e.g. "\u3010d0423e643f\u3011"
_CITE_LOOSE = re.compile(r"[\[(\u3010\uff3b\uff08]\s*(?:ids?|excerpts?|sources?)?\s*[:#\uff1a]?\s*((?:[0-9a-f]{10})(?:\s*[,;&\uff0c\u3001]\s*(?:[0-9a-f]{10}))*)\s*[\])\u3011\uff3d\uff09]", re.I)


def normalize_citations(text: str) -> str:
    """Rewrite every loose citation form into the canonical [id][id] so the checker and the UI both recognise it."""
    def fix(m):
        ids = re.findall(r"[0-9a-f]{10}", m.group(1).lower())
        return "".join(f"[{i}]" for i in ids)
    return _CITE_LOOSE.sub(fix, text or "")
NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
SENT = re.compile(r"(?<=[.!?])\s+|\n+")
SUPPORTED_AT, PARTIAL_AT = 0.6, 0.35
WEIGHT = {"supported": 1.0, "partial": 0.5, "unsupported": 0.0, "invalid_citation": 0.0}


_BULLET = r"(?:[\u2022\-*]|\d+[.)])"
_SOFT_BREAK = re.compile(r"(?<!\n)\n(?!\n)(?!\s*" + _BULLET + r"\s)")  # a lone line break that is not before a bullet
_BLOCK = re.compile(r"\n\s*\n|\n(?=\s*" + _BULLET + r"\s)")  # blank line or a new bullet starts a block


def _unwrap(text: str) -> str:
    """PDF text has hard line breaks inside sentences. Keep a break only at a blank line or where a bullet starts."""
    return _SOFT_BREAK.sub(" ", text or "")


def _pieces(sentence: str, size: int = 40, stride: int = 20) -> list[str]:
    """Table rows and run-on text have no full stops; cut very long 'sentences' into overlapping word windows."""
    words = sentence.split()
    if len(words) <= size + 20:
        return [sentence]
    return [" ".join(words[i:i + size]) for i in range(0, len(words) - stride, stride)]


def _terms(text: str) -> set[str]:
    return {t[:-1] if len(t) > 3 and t.endswith("s") else t for t in tokenize(text)}


def _nums(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in NUM.findall(text)}


def split_claims(answer: str) -> list[dict]:
    """Split an answer into sentences; each keeps the chunk ids cited in it. A citation at the end of a bullet or
    paragraph also covers that bullet's earlier uncited sentences (marked shared=True), the usual convention."""
    claims: list[dict] = []
    for block in _BLOCK.split(_unwrap(normalize_citations(answer))):
        mine: list[dict] = []
        for part in re.split(r"(?<=[.!?])\s+|\n+", block):
            part = part.strip(" \u2022-*\t")
            if not part:
                continue
            ids = [i.lower() for i in dict.fromkeys(CITE.findall(part))]
            text = CITE.sub("", part).strip(" .;:-\u2022")
            if not text:  # a "sentence" that is only a citation belongs to the previous claim
                prev = (mine or claims)[-1:] 
                if prev:
                    prev[0]["cited"] += [i for i in ids if i not in prev[0]["cited"]]
                continue
            mine.append({"text": text, "cited": ids})
        nxt: list[str] = []
        for c in reversed(mine):  # share a later citation backwards within the same bullet
            if c["cited"]:
                nxt = c["cited"]
            elif nxt:
                c["cited"], c["shared"] = list(nxt), True
        claims += mine
    return claims


def _windows(chunk_text: str) -> list[str]:
    """Single sentences and pairs of neighbouring sentences (a claim may span two sentences)."""
    flat = " ".join((chunk_text or "").split())  # unwrap hard line breaks
    sents = [p for s in re.split(r"(?<=[.!?])\s+", flat) if len(s.strip()) > 3 for p in _pieces(s.strip())]
    return sents + [f"{a} {b}" for a, b in zip(sents, sents[1:])]


def _best_window(claim_terms: set[str], chunk: dict) -> tuple[float, str]:
    best, best_w = 0.0, ""
    for w in _windows(chunk["text"]):
        cov = len(claim_terms & _terms(w)) / len(claim_terms)
        if cov > best:
            best, best_w = cov, w
    return best, best_w


def check_faithfulness(answer: str, hits: list[dict]) -> dict:
    by_id = {h["id"]: h for h in hits}
    out = []
    for c in split_claims(answer):
        terms, nums = _terms(c["text"]), _nums(c["text"])
        rec = {"text": c["text"], "cited": c["cited"], "verdict": "", "coverage": 0.0, "evidence": None, "reason": ""}
        valid = [i for i in c["cited"] if i in by_id]
        if not terms:
            rec["verdict"] = "uncheckable"
        elif not c["cited"]:
            rec["verdict"] = "uncited"
            pool = hits  # still show where support could be found, if anywhere
        elif not valid:
            rec.update(verdict="invalid_citation", reason="cited id was not among the retrieved sources")
        else:
            pool = [by_id[i] for i in valid]
        if rec["verdict"] in ("", "uncited"):
            best, best_h, best_w = 0.0, None, ""
            for h in pool:
                cov, w = _best_window(terms, h)
                if cov > best:
                    best, best_h, best_w = cov, h, w
            rec["coverage"] = round(best, 2)
            if best_h is not None and best >= PARTIAL_AT:
                rec["evidence"] = {"chunk_id": best_h["id"], "page": best_h["page"], "sentence": best_w[:300]}
            if rec["verdict"] == "uncited":
                rec["reason"] = "no citation" + (" (but a retrieved passage matches)" if rec["evidence"] else "")
            else:
                have = set().union(*[_nums(h["text"]) for h in pool])
                missing = sorted(nums - have)
                if missing:
                    rec.update(verdict="unsupported", reason="number(s) not in the cited text: " + ", ".join(missing))
                elif best >= SUPPORTED_AT:
                    rec["verdict"] = "supported"
                elif best >= PARTIAL_AT:
                    rec["verdict"] = "partial"
                else:
                    rec.update(verdict="unsupported", reason="little overlap with the cited text")
        if c.get("shared") and not rec["reason"]:
            rec["reason"] = "citation shared with a later sentence of the same bullet"
        out.append(rec)

    scored = [r for r in out if r["verdict"] in WEIGHT]
    counts: dict[str, int] = {}
    for r in out:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    score = round(sum(WEIGHT[r["verdict"]] for r in scored) / len(scored), 3) if scored else None
    label = "n/a" if score is None else "high" if score >= 0.8 else "medium" if score >= 0.5 else "low"
    checkable = [r for r in out if r["verdict"] != "uncheckable"]
    # score = quality of the claims that DO cite something; cited_ratio = how many claims cite at all
    cited_ratio = round(sum(1 for r in checkable if r["cited"]) / len(checkable), 3) if checkable else None
    return {"score": score, "label": label, "cited_ratio": cited_ratio, "counts": counts, "claims": out}
