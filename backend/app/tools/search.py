import logging
from typing import Any, Dict, List, Optional
import httpx
import json

from app.config import settings

logger = logging.getLogger(__name__)


class WebSearchTools:
    """
    A collection of asynchronous utility functions for performing external web searches.

    This class provides functionality to query external search engines (via an API like Serper.dev)
    and retrieve relevant web pages, snippets, and links. It is designed to be called by agents
    when external, general knowledge search is required, beyond the scope of internal
    hospital documents handled by the RAG layer.
    """

    @staticmethod
    async def search_web(query: str, num_results: int = 5) -> List[Dict[str, Any]]:
        """
        Performs a web search using a configured external search API (e.g., Serper.dev).

        The search results typically include a title, a URL link, and a brief snippet
        describing the content of the linked page.

        Args:
            query: The search query string (e.g., "symptoms of dengue fever",
                   "new hospital management protocols").
            num_results: The maximum number of organic search results to return.
                         Defaults to 5. Maximum typically limited by the API (e.g., 10 for Serper).

        Returns:
            A list of dictionaries, where each dictionary represents an organic search result.
            Each result dictionary typically contains:
            - 'title': The title of the search result (str).
            - 'link': The URL of the search result (str).
            - 'snippet': A short summary or description of the page content (str).
            Returns an empty list if the API key is not configured, if the search query is empty,
            or if the search fails due to network issues, API errors, or no relevant results.

        Raises:
            ValueError: If the search query is empty (though handled gracefully by returning empty list).
            httpx.HTTPStatusError: If the external search API returns an HTTP error status (4xx or 5xx).
            Exception: For other unexpected errors during the API call or response parsing.
        """
        if not query:
            logger.warning("Attempted to perform web search with an empty query. Returning empty list.")
            return []

        api_key = settings.EXTERNAL_SEARCH_API_KEY
        if not api_key:
            logger.error(
                "EXTERNAL_SEARCH_API_KEY is not configured in settings. "
                "Web search functionality is unavailable. Please set the 'EXTERNAL_SEARCH_API_KEY' "
                "environment variable or in your .env file."
            )
            return []

        # Using Serper.dev as the external search API endpoint
        search_url = "https://google.serper.dev/search"
        headers = {
            "X-API-KEY": api_key,
            "Content-Type": "application/json",
        }
        payload = json.dumps({
            "q": query,
            "num": num_results,
            "gl": "us",  # Geographic location for the search (e.g., United States)
            "hl": "en",  # Host language (e.g., English)
        })

        logger.info(f"Performing web search for query: '{query[:100]}...' (results={num_results})")

        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(search_url, headers=headers, content=payload, timeout=10.0)
                response.raise_for_status()  # Raise an exception for 4xx/5xx responses

                json_response = response.json()

                # Serper.dev typically returns 'organic' for standard web search results
                organic_results = json_response.get("organic", [])

                formatted_results: List[Dict[str, Any]] = []
                for result in organic_results:
                    formatted_results.append({
                        "title": result.get("title"),
                        "link": result.get("link"),
                        "snippet": result.get("snippet"),
                        # Additional fields like 'displayLink', 'sitelinks', 'position' could be added
                        # if useful for agents.
                    })

                logger.info(f"Successfully retrieved {len(formatted_results)} web search results for '{query}'.")
                return formatted_results

        except httpx.HTTPStatusError as e:
            status_code = e.response.status_code
            response_text = e.response.text
            logger.error(f"HTTP error during web search for '{query}': Status {status_code} - {response_text}")
            return []
        except httpx.RequestError as e:
            logger.error(f"Network error during web search for '{query}': {e}")
            return []
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON response from web search API for '{query}': {e}")
            return []
        except Exception as e:
            logger.exception(f"An unexpected error occurred during web search for '{query}': {e}")
            return []


if __name__ == "__main__":
    import asyncio
    import os
    from app.core import logging as core_logging

    # --- Setup for isolated testing ---
    # Temporarily override settings with a mock or directly set from env for testing
    class TestSettings(settings.__class__):  # Inherit from actual settings to get defaults
        # Overwrite to ensure API key is pulled from os.environ for __main__ test
        # Replace 'YOUR_SERPER_API_KEY_HERE' with a real Serper API key for actual tests.
        # Set this via an environment variable, e.g., export SERPER_API_KEY="sk_..."
        EXTERNAL_SEARCH_API_KEY: Optional[str] = os.environ.get("SERPER_API_KEY", "YOUR_SERPER_API_KEY_HERE")
        LOG_LEVEL: str = "INFO"  # Set log level to INFO for better visibility in tests

    _test_settings_instance = TestSettings()

    # Re-patch global settings object for the duration of this script's execution.
    # This is a temporary hack for __main__ testing and should not be done in a running app.
    settings.EXTERNAL_SEARCH_API_KEY = _test_settings_instance.EXTERNAL_SEARCH_API_KEY
    settings.LOG_LEVEL = _test_settings_instance.LOG_LEVEL

    core_logging.setup_logging()  # Ensure logging is set up for this test execution

    async def main_test_web_search_tools():
        """
        Main function to run comprehensive tests for the WebSearchTools module.
        """
        print("\n--- WebSearchTools Module Test Start ---")

        if settings.EXTERNAL_SEARCH_API_KEY == "YOUR_SERPER_API_KEY_HERE":
            print("\nWARNING: EXTERNAL_SEARCH_API_KEY is not set (or is placeholder).")
            print("To run real web search tests, please set the 'SERPER_API_KEY' "
                  "environment variable with your actual Serper API key.")
            print("Skipping actual web search calls.")
            return

        print(f"Using Serper API Key (masked): {settings.EXTERNAL_SEARCH_API_KEY[:4]}...")

        # Test Case 1: Valid search query
        print("\n--- Test 1: Valid Search Query (Robotic Surgery) ---")
        query_1 = "latest advancements in robotic surgery"
        print(f"Searching for: '{query_1}'")
        results_1 = await WebSearchTools.search_web(query_1, num_results=3)
        if results_1:
            print(f"Found {len(results_1)} results:")
            for i, result in enumerate(results_1):
                print(f"  {i+1}. Title: {result.get('title')}")
                print(f"     Link: {result.get('link')}")
                print(f"     Snippet: {result.get('snippet', '')[:150]}...")
            assert len(results_1) > 0, "Should have found some results for 'robotic surgery'."
            assert all(key in r for r in results_1 for key in ['title', 'link', 'snippet']), \
                   "Results should have 'title', 'link', and 'snippet'."
        else:
            print("No results found or an error occurred for query_1.")
        print("-" * 30)

        # Test Case 2: Another valid query
        print("\n--- Test 2: Another Valid Query (Paracetamol side effects) ---")
        query_2 = "common side effects of paracetamol"
        print(f"Searching for: '{query_2}'")
        results_2 = await WebSearchTools.search_web(query_2, num_results=2)
        if results_2:
            print(f"Found {len(results_2)} results:")
            for i, result in enumerate(results_2):
                print(f"  {i+1}. Title: {result.get('title')}")
                print(f"     Link: {result.get('link')}")
                print(f"     Snippet: {result.get('snippet', '')[:150]}...")
            assert len(results_2) > 0, "Should have found some results for 'paracetamol side effects'."
        else:
            print("No results found or an error occurred for query_2.")
        print("-" * 30)

        # Test Case 3: Empty query
        print("\n--- Test 3: Empty Query ---")
        empty_query_results = await WebSearchTools.search_web("")
        print(f"Results for empty query: {empty_query_results}")
        assert len(empty_query_results) == 0, "Empty query should return an empty list."
        print("-" * 30)

        # Test Case 4: Query with potentially no results (or very few specific results)
        print("\n--- Test 4: Query with potentially few/no relevant results ---")
        query_4 = "xyzzy hospital system non-existent medical procedure 2024"
        print(f"Searching for: '{query_4}'")
        results_4 = await WebSearchTools.search_web(query_4, num_results=1)
        print(f"Results for '{query_4}': {results_4}")
        # Depending on the search engine's indexing, this might still return
        # some tangential results, but the main goal is to ensure it doesn't crash.
        print("-" * 30)

        print("\n--- WebSearchTools Module Test End ---")

    asyncio.run(main_test_web_search_tools())
