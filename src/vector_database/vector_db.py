import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from sentence_transformers import SentenceTransformer


class Result(NamedTuple):
    """One search hit.

    A NamedTuple so results are readable at a glance (`hit.score`) while
    still unpacking like an ordinary tuple.
    """

    text: str
    score: float
    meta: dict


class VectorDB:
    """An in-memory store of documents, searchable by meaning rather than keyword."""

    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        """Load the embedding model and set up an empty store.

        The model is the only heavy part of this class: it is a neural network
        that maps a piece of text to a fixed-length vector (an embedding).
        MiniLM produces 384 numbers per document, no matter how long the text.
        """
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_embedding_dimension()

        # Every document's embedding lives in one big matrix, one row per
        # document. Starting empty means a shape of (0, 384): zero rows, but
        # already the right width, so the first vstack below lines up.
        # float32 rather than float64 halves the memory for no loss of quality.
        self.vectors = np.empty((0, self.dim), dtype=np.float32)

        # docs[i], meta[i] and vectors[i] describe the same document. Keeping
        # these three lists in lockstep is the single invariant of this class.
        self.docs = []
        self.meta = []

    def __len__(self):
        """Number of documents currently stored."""
        return len(self.docs)

    def __repr__(self):
        """A one-line summary, shown whenever you inspect the object.

        Python calls this when you type a variable name at the interactive
        prompt or print the object, so a useful repr means you can check the
        state of a store at any point without writing a print statement.
        """
        return f"VectorDB({len(self.docs)} docs, dim={self.dim}, model={self.model_name!r})"

    def add(self, texts, metadata=None):
        """Embed texts and append them to the store.

        metadata is an optional list of dicts, one per text, used later for
        filtered search. Pass a list of strings, not a single string.
        """
        # A bare string is iterable, so without this check docs.extend("hi")
        # would silently append two documents, "h" and "i", while the model
        # produced a single vector, corrupting the store in a way that only
        # surfaces later.
        if isinstance(texts, str):
            raise TypeError("add() takes a list of strings, not a single string")

        texts = list(texts)
        if not texts:
            return

        if metadata is None:
            metadata = [{} for _ in texts]
        elif len(metadata) != len(texts):
            raise ValueError(f"got {len(texts)} texts but {len(metadata)} metadata entries; they must line up one-to-one")

        # normalize_embeddings=True scales every vector to length 1. That one
        # flag is what lets us use a plain dot product as the similarity score
        # further down. See _score() for why.
        new_vectors = self.model.encode(texts, batch_size=32, normalize_embeddings=True)

        self.vectors = np.vstack([self.vectors, new_vectors.astype(np.float32)])
        self.docs.extend(texts)
        self.meta.extend(metadata)

    def _score(self, query):
        """Return the similarity of every stored document to query.

        Similarity here is cosine similarity: the cosine of the angle between
        two vectors, running from 1.0 (same direction, same meaning) through
        0.0 (unrelated) to -1.0 (opposite). Cosine normally means dividing the
        dot product by both vectors' lengths. But every vector we store is
        already length 1, so those divisions are by 1.0 and the dot product
        is the cosine.

        self.vectors @ q is one matrix-vector multiply: NumPy computes all
        25 (or 25 million) dot products in a single optimised call, rather than
        looping in Python. The result is one score per stored document.
        """
        q = self.model.encode([query], normalize_embeddings=True)[0].astype(np.float32)
        return self.vectors @ q

    def _eligible(self, where):
        """Return the row indices allowed through the where filter.

        where is a dict of exact matches, e.g. {"topic": "ml"}; a document
        must match every key to qualify. With no filter, every row qualifies.
        """
        if not where:
            return np.arange(len(self.docs))

        return np.array(
            [
                i
                for i, m in enumerate(self.meta)
                if all(m.get(key) == value for key, value in where.items())
            ],
            dtype=int,
        )

    def search(self, query, k=5, where=None):
        """Return the k documents most similar to query, best first.

        Returns fewer than k results when the filter (or the store itself)
        holds fewer than k documents.
        """
        scores = self._score(query)

        # Filter before ranking, not after. The tempting shortcut is to score
        # everything and push filtered-out rows to -infinity, but then a filter
        # matching only one document still returns k rows: the one real hit
        # followed by k-1 rejects. Narrowing the candidates first means a
        # non-match can never appear in the output at all.
        candidates = self._eligible(where)
        if len(candidates) == 0:
            return []

        # argsort gives indices that would sort ascending, so reverse for
        # best-first, then keep k. Sorting all n is wasteful for a huge store
        # but it is exact, obvious, and instant at small scale.
        order = candidates[np.argsort(scores[candidates])[::-1]]

        return [Result(self.docs[i], float(scores[i]), self.meta[i]) for i in order[:k]]

    def save(self, directory):
        """Write the store to directory as a .npy matrix plus a .json sidecar.

        The vectors go to NumPy's binary format because it is compact and
        loads without parsing. The text and metadata go to JSON so you can open
        the file and read it.
        """
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)

        np.save(d / "vectors.npy", self.vectors)
        (d / "store.json").write_text(
            json.dumps(
                {
                    "model": self.model_name,
                    "dim": self.dim,
                    "docs": self.docs,
                    "meta": self.meta,
                }
            )
        )

    def load(self, directory):
        """Replace this store's contents with the one saved in directory."""
        d = Path(directory)
        payload = json.loads((d / "store.json").read_text())

        # Embeddings only mean anything relative to the model that produced
        # them. Comparing MiniLM vectors against another model's is not merely
        # less accurate; the numbers are unrelated, and the results would be
        # confident nonsense. Better to refuse loudly.
        if payload["model"] != self.model_name:
            raise ValueError(f"Index was built with {payload['model']}, but this store uses {self.model_name}. Re-encode the documents or load the matching model.")

        vectors = np.load(d / "vectors.npy").astype(np.float32)

        # Cheap guard against a half-written or hand-edited index: the three
        # parallel structures must still agree.
        if vectors.shape != (len(payload["docs"]), payload["dim"]):
            raise ValueError(f"index is inconsistent: {vectors.shape[0]} vectors of width {vectors.shape[1]}, but {len(payload['docs'])} documents at dim {payload['dim']}")

        self.vectors = vectors
        self.docs = payload["docs"]
        self.meta = payload["meta"]
