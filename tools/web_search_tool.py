"""
Web Search Tool.

Uses DuckDuckGo's HTML endpoint via the `duckduckgo-search` package by
default (no API key needed, good for a local demo). Swap in Tavily/SerpAPI
by setting SEARCH_PROVIDER=tavily and TAVILY_API_KEY if you want higher
quality results for a client-facing demo.

Install:
  pip install ddgs
  # optional: pip install tavily-python
"""

import os
from langchain_core.tools import tool

SEARCH_PROVIDER = os.environ.get("SEARCH_PROVIDER", "duckduckgo")


def _search_duckduckgo(query: str, max_results: int = 5):
    # `duckduckgo_search` was renamed to `ddgs`; the old package still imports
    # but returns no results. Prefer the new name, fall back for old installs.
    try:
        from ddgs import DDGS
    except ImportError:
        from duckduckgo_search import DDGS
    results = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=max_results):
            results.append({
                "title": r.get("title", ""),
                "snippet": r.get("body", ""),
                "url": r.get("href", ""),
            })
    return results


def _search_tavily(query: str, max_results: int = 5):
    from tavily import TavilyClient
    client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    resp = client.search(query=query, max_results=max_results)
    return [
        {"title": r.get("title", ""), "snippet": r.get("content", ""), "url": r.get("url", "")}
        for r in resp.get("results", [])
    ]


@tool("web_search")
def web_search(query: str) -> str:
    """
    Search the public web for external context (industry trends, competitor
    news, benchmarks) that isn't available in the internal database or
    internal docs. Returns titles, short snippets, and source URLs.

    Args:
        query: A concise search query (3-6 words works best).
    """
    try:
        if SEARCH_PROVIDER == "tavily":
            results = _search_tavily(query)
        else:
            results = _search_duckduckgo(query)
    except Exception as e:
        return f"ERROR performing web search: {e}"

    if not results:
        return "No results found."

    formatted = []
    for r in results:
        formatted.append(f"- **{r['title']}**\n  {r['snippet']}\n  Source: {r['url']}")
    return "\n\n".join(formatted)
