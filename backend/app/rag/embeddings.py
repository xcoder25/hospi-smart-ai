import logging
from typing import List, Union, Sequence

import google.generativeai as genai
from google.generativeai.types import EmbeddingsResponse, BatchEmbedContentsResponse

from app.config import settings

logger = logging.getLogger(__name__)

# A flag to ensure the Generative AI client is initialized only once.
_genai_client_initialized: bool = False


def initialize_genai_client() -> None:
    """
    Initializes the Google Generative AI client with the API key from application settings.

    This function should be called once at application startup before any embedding
    operations are performed. It checks if the GEMINI_API_KEY is available and
    logs an error if it's missing. Subsequent calls after the first successful
    initialization will be a no-op to prevent redundant configuration.

    Raises:
        ValueError: If the GEMINI_API_KEY is not set in the application settings.
    """
    global _genai_client_initialized
    if _genai_client_initialized:
        logger.debug("Google Generative AI client already initialized.")
        return

    api_key = settings.GEMINI_API_KEY
    if not api_key:
        logger.error(
            "GEMINI_API_KEY is not set. Embedding functionality will be unavailable. "
            "Please ensure it's configured in .env or environment variables."
        )
        raise ValueError(
            "GEMINI_API_KEY is missing. Please set it in .env or environment variables "
            "to enable embedding functionality."
        )

    try:
        genai.configure(api_key=api_key)
        _genai_client_initialized = True
        logger.info("Google Generative AI client initialized successfully.")
    except Exception as e:
        logger.exception(f"Failed to initialize Google Generative AI client: {e}")
        # Re-raise to indicate a critical setup failure
        raise


async def get_text_embedding(
    texts: Union[str, List[str]],
    model_name: str = settings.EMBEDDING_MODEL_NAME,
    task_type: str = "RETRIEVAL_DOCUMENT",
) -> Union[List[float], List[List[float]]]:
    """
    Generates embedding vector(s) for a given text or a list of texts using the
    specified Google Generative AI embedding model.

    This asynchronous function first ensures the Generative AI client is initialized.
    It then calls the `genai.embed_content` method to get the embeddings.
    A common `task_type` for RAG applications, like 'RETRIEVAL_DOCUMENT', is used
    by default.

    Args:
        texts: A single string or a list of strings for which to generate embeddings.
        model_name: The name of the embedding model to use (e.g., "embedding-001").
                    Defaults to `settings.EMBEDDING_MODEL_NAME`.
        task_type: The task type for the embedding model. This helps the model
                   understand the context of the embedding. Common types include
                   "RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY", "SEMANTIC_SIMILARITY",
                   "CLASSIFICATION", "CLUSTERING".

    Returns:
        If `texts` is a single string, returns a `List[float]` representing the
        embedding vector. If `texts` is a list of strings, returns a `List[List[float]]`
        where each inner list is the embedding vector for the corresponding input text.

    Raises:
        ValueError: If the GEMINI_API_KEY is not configured or if the embedding
                    request fails due to API errors or invalid input.
        TypeError: If an unexpected response type is received from the embedding service.
    """
    if not _genai_client_initialized:
        # Attempt to initialize if not already, robust for direct calls or tests
        try:
            initialize_genai_client()
        except ValueError:  # If API key is truly missing, re-raise the original error
            raise

    if not texts:
        logger.warning("Attempted to get embedding for empty input text(s). Returning empty list(s).")
        return [] if isinstance(texts, list) else []

    is_single_text = isinstance(texts, str)
    content_list: List[str] = [texts] if is_single_text else texts

    try:
        # Google's embed_content can take a list of strings and returns a batch response
        # or a single response if 'content' is a single item.
        # We ensure 'content' is always a list for consistent processing of the response.
        response: Union[EmbeddingsResponse, BatchEmbedContentsResponse] = await genai.embed_content(
            model=f"models/{model_name}",
            content=content_list,
            task_type=task_type,
        )

        embeddings_data: List[Sequence[float]] = []

        if isinstance(response, EmbeddingsResponse):
            # This case might occur if genai.embed_content optimizes for single inputs,
            # even if 'content' was passed as a list of one item.
            # The structure might be {'embedding': [...]}
            if 'embedding' in response and isinstance(response['embedding'], Sequence):
                embeddings_data.append(response['embedding'])
            else:
                logger.error(f"Unexpected structure in EmbeddingsResponse: {response}")
                raise ValueError("Embedding response has an unexpected structure.")
        elif isinstance(response, BatchEmbedContentsResponse):
            # The structure is {'embeddings': [{'embedding': [...], ...}, ...]}
            if 'embeddings' in response and isinstance(response['embeddings'], list):
                for item in response['embeddings']:
                    if 'embedding' in item and isinstance(item['embedding'], Sequence):
                        embeddings_data.append(item['embedding'])
                    else:
                        logger.error(f"Unexpected item structure in BatchEmbedContentsResponse: {item}")
                        raise ValueError("Batch embedding response item has an unexpected structure.")
            else:
                logger.error(f"Unexpected structure in BatchEmbedContentsResponse: {response}")
                raise ValueError("Batch embedding response has an unexpected structure.")
        else:
            raise TypeError(f"Received an unexpected response type from embed_content: {type(response)}")

        # Convert Sequence[float] to List[float] for consistency with type hint
        result_embeddings = [list(e) for e in embeddings_data]

        if is_single_text:
            return result_embeddings[0] if result_embeddings else []
        else:
            return result_embeddings

    except Exception as e:
        logger.error(f"Failed to generate embedding for model '{model_name}': {e}", exc_info=True)
        raise ValueError(f"Embedding generation failed: {e}") from e


if __name__ == "__main__":
    import asyncio
    import os

    # --- For direct execution/testing of this file ---
    # This block allows testing the embedding functionality independently.
    # Ensure GEMINI_API_KEY is set in your environment variables or a .env file
    # for this test to run successfully with a real API call.

    # Temporarily override settings with a mock or directly set from env for testing
    class TestSettings(settings.__class__): # Inherit from actual settings to get defaults
        # Overwrite to ensure API key is pulled from os.environ for __main__ test
        GEMINI_API_KEY: str = os.environ.get("GEMINI_API_KEY", "YOUR_GEMINI_API_KEY_HERE")
        # Ensure log level is INFO for local test visibility
        LOG_LEVEL: str = "INFO"

    # Instantiate test settings for this execution context
    _test_settings_instance = TestSettings()

    # Re-patch settings object for the duration of this script's execution
    # This is not ideal for larger apps, but acceptable for a __main__ test block.
    # In a real app, `initialize_logging` and `initialize_genai_client` would be
    # called once at app startup after settings are fully loaded.
    from app.core import logging as core_logging
    core_logging.setup_logging() # Ensure logging is set up for this test

    # Update the module-level settings to our test settings
    # This is a hacky way to ensure our test settings are used
    # without modifying the global 'settings' object outside of __main__.
    # A cleaner approach would be to pass settings explicitly if this wasn't an isolated file.
    settings.GEMINI_API_KEY = _test_settings_instance.GEMINI_API_KEY
    settings.EMBEDDING_MODEL_NAME = _test_settings_instance.EMBEDDING_MODEL_NAME


    async def main_test_embeddings():
        """
        Main function to run tests for the embedding module.
        """
        print("\n--- Embedding Module Test Start ---")
        print(f"Using embedding model: {settings.EMBEDDING_MODEL_NAME}")
        if settings.GEMINI_API_KEY == "YOUR_GEMINI_API_KEY_HERE":
            print("\nWARNING: GEMINI_API_KEY is not set. Using placeholder. Embedding calls will fail.")
            print("Please set the GEMINI_API_KEY environment variable for real tests.")
            # Skip actual API calls if API key is not set
            return

        # Initialize client once
        try:
            initialize_genai_client()
            print("Google Generative AI client initialized for testing.")
        except ValueError as e:
            print(f"Client initialization failed: {e}")
            return

        # Test case 1: Single text embedding
        test_text_single = "A comprehensive guide to hospital patient admission procedures."
        print(f"\n--- Test Case 1: Single text embedding ---")
        print(f"Input: '{test_text_single}'")
        try:
            embedding_single = await get_text_embedding(test_text_single)
            print(f"Successfully generated embedding. Length: {len(embedding_single)}")
            print(f"First 5 dimensions: {embedding_single[:5]}...")
            assert len(embedding_single) > 0, "Single embedding should not be empty."
        except ValueError as e:
            print(f"Error getting single text embedding: {e}")
        except Exception as e:
            print(f"Unexpected error in single text embedding: {e}")

        # Test case 2: Multiple texts embedding
        test_texts_multiple = [
            "Patient's medical history report, including allergies and past surgeries.",
            "Description of common side effects for Acetaminophen.",
            "Hospital policy regarding emergency room triage protocol."
        ]
        print(f"\n--- Test Case 2: Multiple texts embedding ---")
        print(f"Input texts ({len(test_texts_multiple)}): {test_texts_multiple}")
        try:
            embeddings_multiple = await get_text_embedding(test_texts_multiple)
            print(f"Successfully generated {len(embeddings_multiple)} embeddings.")
            for i, emb in enumerate(embeddings_multiple):
                print(f"  Embedding {i+1} length: {len(emb)}. First 5 dimensions: {emb[:5]}...")
                assert len(emb) > 0, f"Embedding {i+1} should not be empty."
            assert len(embeddings_multiple) == len(test_texts_multiple), "Number of embeddings mismatch."
        except ValueError as e:
            print(f"Error getting multiple texts embeddings: {e}")
        except Exception as e:
            print(f"Unexpected error in multiple texts embedding: {e}")

        # Test case 3: Empty string input
        print(f"\n--- Test Case 3: Empty string input ---")
        try:
            empty_str_embedding = await get_text_embedding("")
            print(f"Empty string embedding result: {empty_str_embedding}")
            assert empty_str_embedding == [], "Empty string should return an empty list."
        except ValueError as e:
            print(f"Error getting empty string embedding: {e}")
        except Exception as e:
            print(f"Unexpected error in empty string embedding: {e}")

        # Test case 4: Empty list input
        print(f"\n--- Test Case 4: Empty list input ---")
        try:
            empty_list_embeddings = await get_text_embedding([])
            print(f"Empty list embeddings result: {empty_list_embeddings}")
            assert empty_list_embeddings == [], "Empty list should return an empty list."
        except ValueError as e:
            print(f"Error getting empty list embeddings: {e}")
        except Exception as e:
            print(f"Unexpected error in empty list embedding: {e}")

        print("\n--- Embedding Module Test End ---")

    asyncio.run(main_test_embeddings())
