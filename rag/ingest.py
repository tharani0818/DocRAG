"""Document loading and section-aware chunking. Every chunk keeps doc, page and heading."""
import csv
import hashlib
import io
import re
from pathlib import Path

HEAD = re.compile(r"^(#{1,6}\s+.+|\d+(?:\.\d+){0,3}[.)]?\s+[A-Z].+|[A-Z][A-Z0-9 &,/\-]{3,70})$")
SUPPORTED = {".pdf", ".docx", ".txt", ".md", ".csv"}


def clean_pdf_text(t: str) -> str:
    """Repair common PDF text-layer glitches so numbers and phrases can be matched: '8 .5' -> '8.5', '5 ,000' -> '5,000',
    runs of spaces -> one space, trailing spaces removed."""
    t = re.sub(r"(?<=\d) \.(?=\d)", ".", t)
    t = re.sub(r"(?<=\d) ,(?=\d)", ",", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    return re.sub(r" +\n", "\n", t)


def load_pages(path: Path) -> list[tuple[int, str]]:
    """Return [(page_number, text)]. Non-paginated formats are page 1."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        return [(i + 1, clean_pdf_text(p.extract_text() or "")) for i, p in enumerate(PdfReader(str(path)).pages)]
    if ext == ".docx":
        from docx import Document
        d = Document(str(path))
        parts = []
        for p in d.paragraphs:
            if not p.text.strip():  #skip empty para
                continue
            style = (p.style.name or "") if p.style is not None else ""
            parts.append(f"# {p.text.strip()}" if style.startswith("Heading") or style == "Title" else p.text)
        for t in d.tables:  # table rows as pipe-separated lines
            for r in t.rows:
                parts.append(" | ".join(c.text.strip() for c in r.cells))
        return [(1, "\n".join(parts))]
    if ext in {".txt", ".md", ".csv"}:
        return [(1, path.read_text(errors="ignore"))]
    raise ValueError(f"Unsupported file type: {ext}")


def split_sections(text: str, heading: str = "") -> tuple[list[tuple[str, str]], str]:
    """Split text at detected headings. Returns ([(heading, body)], heading_in_effect_at_end)."""
    sections, buf = [], []
    for line in text.splitlines():
        s = line.strip()
        if s and len(s) <= 80 and not s.endswith((".", ",", ";", ":")) and HEAD.match(s):  #check heading or not
            if "".join(buf).strip():
                sections.append((heading, "\n".join(buf)))
            heading, buf = s.lstrip("# ").strip(), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((heading, "\n".join(buf)))
    return sections, heading


def _tail(s: str, n: int) -> str:
    """Last ~n chars of s, starting on a word boundary."""
    if len(s) <= n:
        return s
    t = s[-n:]
    i = t.find(" ")
    return t[i + 1:] if 0 <= i < len(t) - 1 else t


def _hard_split(p: str, size: int, overlap: int) -> list[str]:
    """Split an over-long paragraph on spaces (never mid-word), with word-aligned overlap."""
    out = []
    while len(p) > size:
        cut = p.rfind(" ", size // 2, size)
        cut = cut if cut > 0 else size
        out.append(p[:cut].strip())
        p = _tail(p[:cut], overlap) + " " + p[cut:].lstrip()
    return out + [p.strip()]


def chunk_text(text: str, size: int = 900, overlap: int = 150) -> list[str]:
    """Paragraph-aware chunker; overlaps and splits always fall on word boundaries."""
    text = re.sub(r"[ \t]+", " ", text).strip()
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n(?=[A-Z0-9•\-])", text) if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if len(cur) + len(p) + 1 <= size:
            cur = f"{cur}\n{p}".strip()
            continue
        if cur:
            chunks.append(cur)
        if len(p) > size:
            parts = _hard_split(p, size, overlap)
            chunks += parts[:-1]
            cur = parts[-1]
        else:
            cur = (_tail(cur, overlap) + "\n" + p).strip() if cur else p
    if cur:
        chunks.append(cur)
    return chunks


def _csv_chunks(text: str, rows_per_chunk: int = 15) -> list[tuple[str, str]]:
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        return []
    header, body = rows[0], rows[1:]
    out = []
    for i in range(0, max(len(body), 1), rows_per_chunk):
        lines = [" | ".join(f"{h}: {v}" for h, v in zip(header, r)) for r in body[i:i + rows_per_chunk]]
        out.append((f"rows {i + 1}-{i + len(lines)}", "\n".join(lines)))
    return [c for c in out if c[1].strip()]


def ingest(path: Path, doc_name: str) -> list[dict]:
    out, n = [], 0

    def emit(page: int, heading: str, text: str):
        nonlocal n
        cid = hashlib.md5(f"{doc_name}:{page}:{n}:{text}".encode()).hexdigest()[:10]
        out.append({"id": cid, "doc": doc_name, "page": page, "n": n, "heading": heading, "text": text})
        n += 1

    if path.suffix.lower() == ".csv":
        for heading, text in _csv_chunks(path.read_text(errors="ignore")):
            emit(1, heading, text)
        return out
    heading = ""
    for page, text in load_pages(path):
        sections, heading = split_sections(text, heading)
        for h, body in sections:
            for c in chunk_text(body):
                emit(page, h, c)
    return out
