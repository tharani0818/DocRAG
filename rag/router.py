import re

from .index import tokenize

_ID = re.compile(r"\b[A-Za-z]{2,}[-_/]?\d+\b|\b\d+[-_/][A-Za-z0-9]+\b")  # INV-2041, ISO27001, 12-B
_DIGIT = re.compile(r"\d")
_QUOTED = re.compile(r"[\"\u201c][^\"\u201d]{2,}[\"\u201d]")
_SEM_START = re.compile(r"^(why|how|explain|describe|summari[sz]e|what (does|do|is|are|happens)|"
                        r"can|could|should|is it|are there|tell me)\b", re.I)


def choose_alpha(query: str, base: float = 0.5, step: float = 0.1,
                 lo: float = 0.15, hi: float = 0.85) -> tuple[float, str]:
    """Return (alpha, reason). alpha = base + step * (semantic_signals - lexical_signals), clamped to [lo, hi]."""
    q = (query or "").strip()
    toks = tokenize(q)
    if not toks:
        return base, "no meaningful words: balanced"
    lex = sem = 0

    #Finding lexicon signals

    why: list[str] = []
    if _ID.search(q):
        lex += 2; why.append("looks like an identifier or code")
    elif _DIGIT.search(q):
        lex += 1; why.append("contains a number")
    if _QUOTED.search(q):
        lex += 2; why.append("quoted phrase")

    #finding proper nuouns

    proper = [w for w in q.split()[1:] if len(w) > 2 and w[0].isupper() and w[1:].islower()]
    if proper:
        lex += 1; why.append("proper noun")
    if len(toks) <= 3:
        lex += 1; why.append("short keyword-style query")
    
    #Finding sematic signals

    if _SEM_START.search(q):
        sem += 1; why.append("question or explain phrasing")
    elif "?" in q:
        sem += 1; why.append("question mark")
    if len(toks) >= 7:
        sem += 2; why.append("long natural-language query")
    elif len(toks) >= 5:
        sem += 1; why.append("descriptive query")
    
    #alpha-formula

    alpha = round(min(hi, max(lo, base + step * (sem - lex))), 2)

    lean = "keyword-leaning" if alpha < base else "semantic-leaning" if alpha > base else "balanced"
    
    return alpha, f"{lean}: " + (", ".join(why) if why else "no strong signal")
