"""Hybrid index: BM25 (keyword) + hashing-embedder vectors (semantic), fused with alpha-weighted RRF.

alpha = 0 -> keyword only, alpha = 1 -> semantic only. Vectors and chunks are kept in one numpy file, so there is no
database to install and nothing to download.
"""
import json
import os
import re
import threading
import zlib
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Plus

_TOK = re.compile(r"\w+")
STOP = frozenset("a an and are as at be been but by for from had has have he her his i if in into is it its of on or "
                 "our she so that the their them then there these they this to was we were what when where which who "
                 "whom will with would you your can do does did than too very shall may also any all each".split())


def tokenize(t: str) -> list[str]:
    """Lower-case word tokens without stopwords (negations like 'not'/'no' are kept)."""
    return [w for w in _TOK.findall(t.lower()) if w not in STOP]


class HashingEmbedder:
    """Signed feature hashing of words, word pairs and character trigrams (pure numpy, works offline)."""
    name = "hash-1024"
    dim = 1024

    def _feats(self, text: str):
        toks = [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in tokenize(text)]
        yield from toks
        yield from (f"{a}_{b}" for a, b in zip(toks, toks[1:]))
        for w in toks:
            if len(w) > 4:
                yield from (f"#{w[i:i + 3]}" for i in range(len(w) - 2))

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            for f in self._feats(t):
                h = zlib.crc32(f.encode())
                out[i, h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
            out[i] = np.sign(out[i]) * np.sqrt(np.abs(out[i]))
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def ctx(c: dict) -> str:
    """Text used for indexing: document + section heading prefix + chunk text."""
    head = f"{c['doc']} | {c['heading']}" if c.get("heading") else c["doc"]
    return f"{head}\n{c['text']}"


class NumpyStore:
    """A float32 matrix plus the chunk list, saved atomically as one file (store.npz). Brute-force cosine search."""
    kind = "numpy"

    def __init__(self, folder: Path):
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.file = self.dir / "store.npz"
        self.chunks: list[dict] = []
        self.mat = np.zeros((0, 0), dtype="float32")
        if self.file.exists():
            z = np.load(self.file, allow_pickle=False)
            chunks, mat = json.loads(str(z["chunks_json"])), z["mat"].astype("float32")
            if len(chunks) == len(mat):
                self.chunks, self.mat = chunks, mat

    def _save(self):
        tmp = self.dir / "store.tmp.npz"
        np.savez(tmp, mat=self.mat, chunks_json=np.array(json.dumps(self.chunks)))
        os.replace(tmp, self.file)  # one file, one atomic swap: vectors and chunks can never disagree

    def upsert(self, chunks: list[dict], vecs: np.ndarray):
        vecs = np.asarray(vecs, dtype="float32")
        replaced = {c["id"] for c in chunks}
        keep = [i for i, c in enumerate(self.chunks) if c["id"] not in replaced]
        old = self.mat[keep] if keep else np.zeros((0, vecs.shape[1]), dtype="float32")
        self.chunks = [self.chunks[i] for i in keep] + [dict(c) for c in chunks]
        self.mat = np.vstack([old, vecs]) if len(old) else vecs.copy()
        self._save()

    def all_chunks(self) -> list[dict]:
        return [dict(c) for c in self.chunks]

    def query(self, qvec: np.ndarray, n: int, doc: str | None) -> list[tuple[str, float]]:
        """Best-first (chunk id, cosine similarity)."""
        idx = [i for i, c in enumerate(self.chunks) if doc is None or c["doc"] == doc]
        if not idx:
            return []
        sims = self.mat[idx] @ np.asarray(qvec, dtype="float32")  # unit vectors, so dot product = cosine
        return [(self.chunks[idx[j]]["id"], float(sims[j])) for j in np.argsort(-sims)[:n]]

    def vectors(self, ids: list[str]) -> dict[str, np.ndarray]:
        pos = {c["id"]: i for i, c in enumerate(self.chunks)}
        return {cid: self.mat[pos[cid]] for cid in ids if cid in pos}

    def delete_doc(self, doc: str):
        keep = [i for i, c in enumerate(self.chunks) if c["doc"] != doc]
        dim = self.mat.shape[1] if self.mat.ndim == 2 else 0
        self.chunks = [self.chunks[i] for i in keep]
        self.mat = self.mat[keep] if keep else np.zeros((0, dim), dtype="float32")
        self._save()

    def reset(self):
        self.chunks, self.mat = [], np.zeros((0, 0), dtype="float32")
        self._save()


class ChromaStore:
    """Persistent ChromaDB vector store. BM25 remains in HybridIndex."""
    kind = "chromadb"

    def __init__(self, folder: Path, legacy_folder: Path | None = None):
        try:
            import chromadb
        except ImportError as e:
            raise RuntimeError("ChromaDB is required. Install dependencies with: pip install -r requirements.txt") from e
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.dir))
        self.collection = self.client.get_or_create_collection(
            name="docrag_chunks", metadata={"hnsw:space": "cosine"}
        )
        # Import existing NumPy vectors once, preserving existing uploaded documents.
        if self.collection.count() == 0 and legacy_folder and (Path(legacy_folder) / "store.npz").exists():
            legacy = NumpyStore(Path(legacy_folder))
            if legacy.chunks and len(legacy.mat) == len(legacy.chunks):
                self.upsert(legacy.chunks, legacy.mat)

    @property
    def chunks(self):
        got = self.collection.get(include=["documents", "metadatas"])
        return [{"id": cid, "text": txt, **(meta or {})}
                for cid, txt, meta in zip(got.get("ids", []), got.get("documents", []), got.get("metadatas", []))]

    def upsert(self, chunks, vecs):
        if not chunks:
            return
        metadata = [{k: v for k, v in c.items() if k not in ("id", "text") and v is not None} for c in chunks]
        self.collection.upsert(
            ids=[str(c["id"]) for c in chunks],
            embeddings=np.asarray(vecs, dtype="float32").tolist(),
            documents=[str(c["text"]) for c in chunks],
            metadatas=metadata,
        )

    def all_chunks(self):
        return self.chunks

    def query(self, qvec, n, doc):
        if self.collection.count() == 0:
            return []
        args = {"query_embeddings": [np.asarray(qvec, dtype="float32").tolist()],
                "n_results": min(n, self.collection.count()), "include": ["distances"]}
        if doc is not None:
            args["where"] = {"doc": doc}
        result = self.collection.query(**args)
        ids, distances = (result.get("ids") or [[]])[0], (result.get("distances") or [[]])[0]
        return [(cid, float(1.0 - dist)) for cid, dist in zip(ids, distances)]

    def vectors(self, ids):
        if not ids:
            return {}
        got = self.collection.get(ids=[str(x) for x in ids], include=["embeddings"])
        embs = got.get("embeddings")
        return {cid: np.asarray(v, dtype="float32")
                for cid, v in zip(got.get("ids", []), embs if embs is not None else [])}

    def delete_doc(self, doc):
        self.collection.delete(where={"doc": doc})

    def reset(self):
        self.client.delete_collection("docrag_chunks")
        self.collection = self.client.get_or_create_collection(
            name="docrag_chunks", metadata={"hnsw:space": "cosine"}
        )


class HybridIndex:
    """Chunks + vectors live in the store; the chunk list is mirrored in memory because BM25 needs the text."""

    def __init__(self, store_dir: str):
        self.dir = Path(store_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self._model = None
        self.store = ChromaStore(self.dir / "chroma", legacy_folder=self.dir / "numpy")
        self.chunks: list[dict] = []
        self._by_id: dict[str, dict] = {}
        self.bm25: BM25Plus | None = None
        self._load()

    @property
    def embedder(self) -> HashingEmbedder:
        if self._model is None:
            self._model = HashingEmbedder()
        return self._model

    @property
    def embed_name(self) -> str:
        return self.embedder.name

    def _embed(self, texts: list[str]) -> np.ndarray:
        return self.embedder.encode(texts)

    def _save_meta(self):
        (self.dir / "meta.json").write_text(json.dumps({"embedder": self.embed_name}))

    def _load(self):
        meta = self.dir / "meta.json"
        old = json.loads(meta.read_text()).get("embedder") if meta.exists() else None
        self.chunks = self.store.all_chunks()
        if self.chunks and old != self.embed_name:  # embedder changed -> re-embed what is stored
            self.store.reset()
            self.store.upsert(self.chunks, self._embed([ctx(c) for c in self.chunks]))
            self._save_meta()
        self._rebuild_bm25()

    def _rebuild_bm25(self):
        self.chunks.sort(key=lambda c: (c["doc"], c.get("n", 0)))
        self._by_id = {c["id"]: c for c in self.chunks}
        self.bm25 = BM25Plus([tokenize(ctx(c)) for c in self.chunks]) if self.chunks else None

    def add(self, chunks: list[dict]):
        if not chunks:
            return
        new = self._embed([ctx(c) for c in chunks])  # slow part runs outside the lock
        with self.lock:
            self.store.upsert(chunks, new)
            self.chunks += chunks
            self._rebuild_bm25()
            self._save_meta()

    def remove(self, doc: str):
        with self.lock:
            self.store.delete_doc(doc)
            self.chunks = [c for c in self.chunks if c["doc"] != doc]
            self._rebuild_bm25()

    def documents(self) -> list[dict]:
        with self.lock:
            docs: dict[str, dict] = {}
            for c in self.chunks:
                d = docs.setdefault(c["doc"], {"name": c["doc"], "chunks": 0, "pages": 0})
                d["chunks"] += 1
                d["pages"] = max(d["pages"], c["page"])
            return list(docs.values())

    def search(self, query: str, k: int = 8, alpha: float = 0.5, doc: str | None = None, rrf_k: int = 60) -> list[dict]:
        """Each retriever contributes its top-n candidates; weighted reciprocal-rank fusion merges the two lists."""
        qvec = self._embed([query])[0] if self.chunks else None
        with self.lock:
            if not self.chunks or self.bm25 is None:
                return []
            idx = [i for i, c in enumerate(self.chunks) if doc is None or c["doc"] == doc]
            if not idx:
                return []
            ids = [self.chunks[i]["id"] for i in idx]
            kw_all = self.bm25.get_scores(tokenize(query))[idx]
            kw = dict(zip(ids, kw_all))
            n = max(k * 5, 50)
            kw_rank = {ids[j]: r for r, j in enumerate(np.argsort(-kw_all)[:n]) if kw_all[j] > 0}

            sem: dict[str, float] = {}
            usable = float(np.linalg.norm(qvec)) > 0  # an all-stopword query embeds to a zero vector
            if usable:
                sem = dict(self.store.query(qvec, min(n, len(idx)), doc))
            sem_rank = {cid: r for r, cid in enumerate(sem)}  # dict keeps the store's best-first order
            lacking = [cid for cid in kw_rank if cid not in sem]
            if lacking and usable:  # keyword-only hits: fetch their vectors to report a cosine
                for cid, v in self.store.vectors(lacking).items():
                    sem[cid] = float(np.dot(qvec, v))

            fused = []
            for cid in set(kw_rank) | set(sem_rank):
                kp = (1 - alpha) / (rrf_k + kw_rank[cid] + 1) if cid in kw_rank else 0.0
                sp = alpha / (rrf_k + sem_rank[cid] + 1) if cid in sem_rank else 0.0
                fused.append((kp + sp, kp, sp, cid))
            if not fused:
                return []
            fused.sort(reverse=True)
            top = fused[0][0] or 1.0
            return [{**self._by_id[cid], "score": round(s / top, 4), "keyword_share": round(kp / s, 3) if s else 0,
                     "bm25": round(float(kw[cid]), 3), "cosine": round(sem.get(cid, 0.0), 3)}
                    for s, kp, sp, cid in fused[:k]]
