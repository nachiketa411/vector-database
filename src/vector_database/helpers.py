WIDTH = 64

def header(title):
    print(f"\n{title}\n{'-' * len(title)}")

def show(results):
    if not results:
        print("  (no matches)")
    for hit in results:
        text = hit.text if len(hit.text) <= WIDTH else hit.text[:WIDTH - 1] + "..."
        print(f"  {hit.score:+.3f}  [{hit.meta['topic']:<7}]  {text}")
    print()