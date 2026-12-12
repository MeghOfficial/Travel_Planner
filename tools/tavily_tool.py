import os
from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()

def tavily_search(query: str, max_results: int = 5) -> str:
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return "Tavily search error: TAVILY_API_KEY is missing in your .env file."

    try:
        client = TavilyClient(api_key=api_key)
        response = client.search(
            query=query,
            search_depth="basic",
            max_results=max_results,
        )
    except Exception as e:
        return f"Tavily search failed: {e}"

    raw_results = response.get("results", [])
    if not raw_results:
        return "No web results found for this query."

    results = []
    for i, r in enumerate(raw_results, 1):
        title = r.get("title", "Unknown")
        url = r.get("url", "")
        snippet = r.get("content", "").strip()
        if len(snippet) > 300:
            snippet = snippet[:300].rsplit(" ", 1)[0] + "..."

        results.append(f"{i}. **{title}**\n   {url}\n   {snippet}")

    return "\n\n".join(results)


if __name__ == "__main__":
    print(tavily_search("Best budget hotels in Tokyo near Shibuya", max_results=3))