import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from vector_database.helpers import header, show


def main() -> None:
    load_dotenv()
    from vector_database.corpus import DOCS, META
    from vector_database.vector_db import VectorDB

    header("2. Building the index")
    t0 = time.perf_counter()
    db = VectorDB()
    load_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    db.add(DOCS, META)
    encode_seconds = time.perf_counter() - t0

    print(f"  {db!r}")
    print(f"  model load:  {load_seconds:5.2f}s")
    print(f"  encoding:    {encode_seconds:5.2f}s   for {len(db)} documents "
          f"({encode_seconds / len(db) * 1000:.0f} ms each)")
    print(f"  index size:  {db.vectors.nbytes / 1024:5.1f} KiB  "
          f"{db.vectors.shape} of {db.vectors.dtype}")

    header("3. First Search")
    query = "what keeps a cell supplied with energy?"
    print(f'  query:  "{query}"\n')
    show(db.search(query, k=3))

    header("4. Searching without sharing a single word")
    for query in ("why does my loaf taste sour", "superheroes"):
        print(f'  query: "{query}"\n')
        show(db.search(query, k=3))

    header("5. Reading the scores")
    query = "the best way to change a tyre"
    print(f'  query: "{query}"\n')
    show(db.search(query, k=3))

    header("6. Narrowing results with metadata")
    query = "what keeps a cell supplied with energy?"
    print(f'  query: "{query}"  (no filter)\n')
    show(db.search(query, k=4))

    print(f'  query: "{query}"  where={{"topic": "bio"}}\n')
    show(db.search(query, k=4, where={"topic": "bio"}))

    header("7. A filter narrower than k")
    print('  query: "bread"  where={"topic": "music"}, k=5\n')
    results = db.search("bread", k=5, where={"topic": "music"})
    show(results)
    print(f"  asked for 5, got {len(results)}\n")

    print('  query: "bread"  where={"topic": "astrology"}\n')
    show(db.search("bread", k=5, where={"topic": "astrology"}))

    header("8. Guard rails")
    for label, texts, metadata in [
        ("a single string instead of a list", "one document", None),
        ("metadata that does not line up", ["a", "b", "c"], [{"topic": "x"}]),
    ]:
        try:
            db.add(texts, metadata)
        except (TypeError, ValueError) as err:
            print(f"  {label}:\n    {type(err).__name__}: {err}\n")

    header("9. Saving and loading")
    db.save("index")
    for path in sorted(Path("index").iterdir()):
        print(f"  {path}  {path.stat().st_size / 1024:6.1f} KiB")

    reopened = VectorDB()
    reopened.load("index")
    print(f"\n  reopened: {reopened!r}")
    print(f"  vectors identical:  {np.array_equal(db.vectors, reopened.vectors)}")
    print(f"  same top hit:       {reopened.search('superheroes', k=1)[0].text[:44]}...")

    header("10. How this scales")
    runs = 50
    t0 = time.perf_counter()
    for _ in range(runs):
        db.search("memory safety without a garbage collector", k=5)
    print(f"  {(time.perf_counter() - t0) / runs * 1000:.1f} ms per query "
          f"over {len(db)} documents\n")

    # initialize a random number generator
    # seed it with 0, so the numbers are reproducible
    rng = np.random.default_rng(0)
    # generate 100K X 384 vector embeddings (miniLM produces 384 dimensional embeddings)
    big = rng.random((100_000, db.dim), dtype=np.float32)
    # normalize each vector, perform L2 Normalization
    # axis=1: normalize each row
    # keepdims: preserve the second dimension
    # division: to reduce the magnitude to 1
    big /= np.linalg.norm(big, axis=1, keepdims=True)
    # dimensions: (384,)
    query_vector = big[0]

    def milliseconds(work, repeats=20):
        work()
        t0 = time.perf_counter()
        for _ in range(repeats):
            work()
        return (time.perf_counter() - t0) / repeats * 1000

    print(f"  {'documents':>12}  {'memory':>9}  {'scan':>9}  {'rank':>9}")
    for n in (1_000, 10_000, 100_000):
        rows = big[:n]
        '''
            0. db_rows x query vector i.e. (n x 384) . (384, )
            1. calculates the cosine similarity, why?
            2. Since big was normalized, its magnitude is 1, similarly, ||query vector|| = 1
            3. cosine similarity(a, b) = a.b / ||a||.||b|| => cosine_similarity = a.b
        '''
        scores = rows @ query_vector
        scan_ms = milliseconds(lambda: rows @ query_vector)
        rank_ms = milliseconds(lambda: np.argsort(scores)[::-1][:5])
        print(f"  {n:>12,}  {rows.nbytes / 1024 ** 2:>7.1f} MB  "
              f"{scan_ms:>6.2f} ms  {rank_ms:>6.2f} ms")

if __name__ == "__main__":
    main()