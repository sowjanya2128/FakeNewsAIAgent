
from ddgs import DDGS

def search_evidence(claim, max_results=5):
    results = []

    try:
        with DDGS() as ddgs:
            search_results = ddgs.text(
                claim,
                max_results=max_results
            )

            for result in search_results:
                results.append({
                    "title": result.get("title", ""),
                    "snippet": result.get("body", ""),
                    "url": result.get("href", "")
                })

    except Exception as e:
        print("Web search error:", e)

    return results