import logging
from typing import List, Dict, Any, Optional, Union
import uuid

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from app.config import settings
from app.rag.embeddings import get_text_embedding, initialize_genai_client
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# Default embedding dimension for Google's `embedding-001` model.
# This value (768) is standard for `embedding-001` and `text-embedding-004`.
# It should be confirmed against the actual model if it changes or if a different
# embedding model is used that has a different output dimension.
EMBEDDING_DIMENSION = 768


class RetrievedDocument(BaseModel):
    """
    Schema for a document retrieved from the vector store.
    """
    id: str = Field(..., description="Unique identifier of the retrieved document.")
    text: str = Field(..., description="The textual content of the retrieved document chunk.")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Arbitrary metadata associated with the document.")
    score: Optional[float] = Field(None, description="Similarity score of the document relative to the query, if applicable.")


# Global Qdrant client instance
_qdrant_client: Optional[QdrantClient] = None
_qdrant_client_initialized: bool = False


def get_qdrant_client() -> QdrantClient:
    """
    Returns the initialized Qdrant client instance.

    If the client is not yet initialized, it will initialize it using the
    `VECTOR_DB_URL` from application settings. This function ensures a singleton
    client instance is used throughout the application to manage connections efficiently.

    Returns:
        QdrantClient: An initialized Qdrant client.

    Raises:
        ValueError: If `VECTOR_DB_URL` is not configured in the application settings.
        Exception: If there's an issue connecting to the Qdrant instance at the specified URL.
    """
    global _qdrant_client, _qdrant_client_initialized

    if not _qdrant_client_initialized or _qdrant_client is None:
        vector_db_url = settings.VECTOR_DB_URL
        if not vector_db_url:
            logger.error(
                "VECTOR_DB_URL is not set. Qdrant client cannot be initialized. "
                "Please ensure it's configured in .env or environment variables."
            )
            raise ValueError(
                "VECTOR_DB_URL is missing. Please set it in .env or environment variables "
                "to enable vector store functionality."
            )

        try:
            # QdrantClient can connect to a remote instance (e.g., via http://localhost:6333)
            # or manage an in-memory instance (e.g., path=":memory:") or a local file-based one.
            _qdrant_client = QdrantClient(url=vector_db_url, prefer_grpc=False) # prefer_grpc=False for HTTP
            _qdrant_client_initialized = True
            logger.info(f"Qdrant client initialized for URL: {vector_db_url}")
        except Exception as e:
            logger.exception(f"Failed to initialize Qdrant client with URL '{vector_db_url}': {e}")
            raise

    return _qdrant_client


async def initialize_vector_store() -> None:
    """
    Initializes the vector store by ensuring the Qdrant client is ready
    and the target collection exists with the correct configuration.

    This function should be called once at application startup. It also ensures
    the Generative AI client for embeddings is initialized, as it's a prerequisite
    for vector operations like adding documents.
    """
    logger.info("Initializing vector store...")
    try:
        # Ensure embedding client is initialized first, as it's a core dependency
        initialize_genai_client()
        logger.info("Generative AI client for embeddings confirmed initialized.")

        client = get_qdrant_client()
        collection_name = settings.VECTOR_DB_COLLECTION_NAME

        # Check if collection exists and create it if not
        if not await client.collection_exists(collection_name=collection_name):
            logger.info(f"Collection '{collection_name}' does not exist. Creating it...")
            await client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=EMBEDDING_DIMENSION,
                    distance=models.Distance.COSINE  # Cosine similarity is common for embeddings
                ),
                # Optional: Configure sharding, replication, and quantization for production
                # For example: replication_factor=2, on_disk_payload=True
            )
            logger.info(f"Collection '{collection_name}' created successfully with {EMBEDDING_DIMENSION} dimensions.")
        else:
            logger.info(f"Collection '{collection_name}' already exists.")
            # Optional: Check and update collection config if needed
            # current_config = await client.get_collection(collection_name=collection_name)
            # if current_config.config.vectors.size != EMBEDDING_DIMENSION:
            #     logger.warning(f"Collection '{collection_name}' has mismatched vector size. Expected {EMBEDDING_DIMENSION}, got {current_config.config.vectors.size}.")

        # Perform a simple check to ensure active connection and collection health
        collection_info = await client.get_collection(collection_name=collection_name)
        logger.info(f"Vector store successfully initialized and connected to collection '{collection_name}'. "
                    f"Collection status: {collection_info.status.value}, "
                    f"Vector count: {collection_info.points_count or 0}")

    except ValueError as e:
        logger.error(f"Vector store initialization failed due to configuration error: {e}")
        raise
    except Exception as e:
        logger.exception(f"An unexpected error occurred during vector store initialization: {e}")
        raise


async def add_documents(
    texts: List[str],
    metadatas: Optional[List[Dict[str, Any]]] = None,
    ids: Optional[List[Union[str, int]]] = None,
    collection_name: str = settings.VECTOR_DB_COLLECTION_NAME,
) -> List[Union[str, int]]:
    """
    Adds a list of documents (texts and their associated metadata) to the vector store.

    Each document chunk is embedded using the configured embedding model and stored
    as a point in the specified Qdrant collection. If `ids` are not provided,
    unique UUIDs will be generated for each document.

    Args:
        texts: A list of strings, where each string is a document chunk to be stored.
        metadatas: An optional list of dictionaries, where each dictionary contains
                   metadata for the corresponding text chunk. The length must match `texts`.
        ids: An optional list of unique identifiers (strings or integers) for each document.
             If not provided, UUIDs will be generated. The length must match `texts`.
        collection_name: The name of the Qdrant collection to add documents to.
                         Defaults to `settings.VECTOR_DB_COLLECTION_NAME`.

    Returns:
        List[Union[str, int]]: A list of IDs for the documents that were successfully added.

    Raises:
        ValueError: If `texts` is empty, or if `metadatas` or `ids` lists
                    do not match the length of `texts`.
        Exception: For any errors during embedding generation or upserting to Qdrant.
    """
    if not texts:
        logger.warning("Attempted to add an empty list of documents to the vector store. No action taken.")
        return []

    if metadatas and len(metadatas) != len(texts):
        raise ValueError("Length of 'metadatas' must match length of 'texts' when provided.")
    if ids and len(ids) != len(texts):
        raise ValueError("Length of 'ids' must match length of 'texts' when provided.")

    logger.info(f"Adding {len(texts)} document(s) to collection '{collection_name}'...")

    try:
        # 1. Generate embeddings for all texts
        # The task_type 'RETRIEVAL_DOCUMENT' is appropriate when embedding documents for later retrieval.
        embeddings: List[List[float]] = await get_text_embedding(texts, task_type="RETRIEVAL_DOCUMENT")
        if len(embeddings) != len(texts):
            raise ValueError(f"Expected {len(texts)} embeddings but received {len(embeddings)}. "
                             "Embedding generation might have failed for some texts.")

        # 2. Prepare points for upsert
        points_to_upsert: List[models.PointStruct] = []
        generated_ids: List[Union[str, int]] = []

        for i, (text, embedding) in enumerate(zip(texts, embeddings)):
            doc_id = ids[i] if ids else str(uuid.uuid4())
            
            # Combine original text with provided metadata in the payload
            payload: Dict[str, Any] = {"text": text}
            if metadatas and metadatas[i]:
                payload.update(metadatas[i])

            points_to_upsert.append(
                models.PointStruct(
                    id=doc_id,
                    vector=embedding,
                    payload=payload
                )
            )
            generated_ids.append(doc_id)

        # 3. Upsert points to Qdrant
        client = get_qdrant_client()
        # `wait=True` ensures the operation is completed before returning,
        # which is good for immediate consistency.
        response = await client.upsert(
            collection_name=collection_name,
            points=points_to_upsert,
            wait=True
        )
        logger.info(f"Successfully added {len(texts)} documents to Qdrant. Status: {response.status.value}")
        return generated_ids

    except ValueError as ve:
        logger.error(f"Error during document preparation or embedding for vector store: {ve}")
        raise
    except Exception as e:
        logger.exception(f"Failed to add documents to vector store collection '{collection_name}': {e}")
        raise


async def search_documents(
    query_text: str,
    limit: int = 5,
    collection_name: str = settings.VECTOR_DB_COLLECTION_NAME,
    min_score: Optional[float] = None,
    filter_params: Optional[models.Filter] = None,
) -> List[RetrievedDocument]:
    """
    Performs a similarity search in the vector store for documents relevant to the query text.

    The query text is first embedded, and then the vector store is queried for the
    most similar document chunks. Results can be filtered by metadata and a minimum
    similarity score.

    Args:
        query_text: The text string representing the query or question.
        limit: The maximum number of relevant documents to retrieve.
        collection_name: The name of the Qdrant collection to search within.
                         Defaults to `settings.VECTOR_DB_COLLECTION_NAME`.
        min_score: Optional minimum similarity score for retrieved documents.
                   Documents with scores below this will be filtered out.
        filter_params: Optional Qdrant `Filter` object to apply metadata filtering
                       to the search results (e.g., {"patient_id": "P001"}).

    Returns:
        List[RetrievedDocument]: A list of `RetrievedDocument` objects, ordered by relevance (highest score first).

    Raises:
        ValueError: If the `query_text` is empty.
        Exception: For any errors during embedding the query or searching Qdrant.
    """
    if not query_text:
        logger.warning("Attempted to search with an empty query text. Returning an empty list.")
        return []

    logger.info(f"Searching for documents related to query: '{query_text[:70]}...' "
                f"in collection '{collection_name}' (limit={limit}, min_score={min_score}).")

    try:
        # 1. Generate embedding for the query text
        # The task_type 'RETRIEVAL_QUERY' is appropriate when embedding a query for retrieval.
        query_embedding: List[float] = await get_text_embedding(query_text, task_type="RETRIEVAL_QUERY")

        # 2. Perform search in Qdrant
        client = get_qdrant_client()
        search_result_points: List[models.ScoredPoint] = await client.search(
            collection_name=collection_name,
            query_vector=query_embedding,
            limit=limit,
            score_threshold=min_score,
            query_filter=filter_params, # Apply metadata filter
            with_payload=True,  # Ensure original text and metadata are returned
            with_vectors=False, # No need to return the vectors themselves, save bandwidth
        )

        # 3. Convert Qdrant results to RetrievedDocument schema
        retrieved_documents: List[RetrievedDocument] = []
        for point in search_result_points:
            if point.payload and "text" in point.payload:
                doc_text = point.payload.pop("text")  # Extract text, remaining payload is metadata
                retrieved_documents.append(
                    RetrievedDocument(
                        id=str(point.id),  # Ensure ID is string for consistency
                        text=doc_text,
                        metadata=point.payload,
                        score=point.score,
                    )
                )
            else:
                logger.warning(f"Skipping Qdrant point {point.id} due to missing 'text' in payload. "
                               "Payload: {point.payload}")

        logger.info(f"Found {len(retrieved_documents)} relevant document(s) for the query.")
        return retrieved_documents

    except ValueError as ve:
        logger.error(f"Error during query embedding or search setup: {ve}")
        raise
    except UnexpectedResponse as ure:
        logger.error(f"Qdrant API error during search: {ure.status_code} - {ure.content}")
        raise Exception(f"Qdrant search failed: {ure.content}") from ure
    except Exception as e:
        logger.exception(f"Failed to search documents in vector store collection '{collection_name}': {e}")
        raise


async def delete_collection(collection_name: str = settings.VECTOR_DB_COLLECTION_NAME) -> bool:
    """
    Deletes the specified Qdrant collection.

    This operation is irreversible and will remove all documents and vectors
    within the collection. Use with caution.

    Args:
        collection_name: The name of the collection to delete.
                         Defaults to `settings.VECTOR_DB_COLLECTION_NAME`.

    Returns:
        bool: True if the collection was successfully deleted or didn't exist, False otherwise.
    """
    client = get_qdrant_client()
    try:
        if await client.collection_exists(collection_name=collection_name):
            logger.warning(f"Attempting to delete collection '{collection_name}'. This is irreversible.")
            await client.delete_collection(collection_name=collection_name)
            logger.info(f"Collection '{collection_name}' deleted successfully.")
            return True
        else:
            logger.info(f"Collection '{collection_name}' does not exist, no deletion needed.")
            return True
    except Exception as e:
        logger.exception(f"Failed to delete collection '{collection_name}': {e}")
        return False


if __name__ == "__main__":
    import asyncio
    import os
    from app.core import logging as core_logging

    # --- Setup for isolated testing ---
    # Temporarily override settings with a mock or directly set from env for testing
    class TestSettings(settings.__class__): # Inherit from actual settings to get defaults
        # Overwrite to ensure API key is pulled from os.environ for __main__ test
        GEMINI_API_KEY: str = os.environ.get("GEMINI_API_KEY", "YOUR_GEMINI_API_KEY_HERE")
        # Default to local Qdrant, can be overridden by env var
        VECTOR_DB_URL: str = os.environ.get("VECTOR_DB_URL", "http://localhost:6333")
        VECTOR_DB_COLLECTION_NAME: str = "test_hospital_docs_rag" # Use a dedicated test collection
        LOG_LEVEL: str = "INFO" # Set log level to INFO for better visibility in tests

    _test_settings_instance = TestSettings()

    # Re-patch global settings object for the duration of this script's execution.
    # This is a temporary hack for __main__ testing and should not be done in a running app.
    settings.GEMINI_API_KEY = _test_settings_instance.GEMINI_API_KEY
    settings.VECTOR_DB_URL = _test_settings_instance.VECTOR_DB_URL
    settings.VECTOR_DB_COLLECTION_NAME = _test_settings_instance.VECTOR_DB_COLLECTION_NAME
    settings.LOG_LEVEL = _test_settings_instance.LOG_LEVEL

    core_logging.setup_logging() # Ensure logging is set up for this test execution

    async def main_test_vector_store():
        """
        Main function to run comprehensive tests for the vector store module.
        """
        print("\n--- Vector Store Module Test Start ---")
        print(f"Using Vector DB URL: {settings.VECTOR_DB_URL}")
        print(f"Using Collection Name: {settings.VECTOR_DB_COLLECTION_NAME}")

        if settings.GEMINI_API_KEY == "YOUR_GEMINI_API_KEY_HERE":
            print("\nWARNING: GEMINI_API_KEY is not set. Embedding calls will fail.")
            print("Please set the GEMINI_API_KEY environment variable for real tests.")
            return

        if "localhost:6333" in settings.VECTOR_DB_URL:
            print("\nNOTE: Ensure Qdrant is running locally at "
                  f"{settings.VECTOR_DB_URL} for these tests to connect.")
            print("  You can run Qdrant with `docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant`")

        try:
            # 0. Clean up any previous test collection first
            print("\n--- Test 0: Initial Cleanup ---")
            await delete_collection()
            print("-" * 30)

            # 1. Initialize and ensure collection exists
            print("\n--- Test 1: Initialize Vector Store ---")
            await initialize_vector_store()
            print("-" * 30)

            # 2. Add documents
            print("\n--- Test 2: Add Documents ---")
            test_texts = [
                "The patient's primary diagnosis is type 2 diabetes mellitus and hypertension.",
                "Administer 500mg of paracetamol every 4-6 hours for moderate pain relief. Do not exceed 4 doses per day.",
                "Hospital policy states visitors are allowed between 9 AM and 8 PM daily. Children under 12 must be accompanied by an adult.",
                "Detailed patient record from emergency admission on 2023-10-26, chief complaint was acute chest pain, no cardiac markers elevated.",
                "Guidelines for sterile procedure in operating theatres to prevent post-operative infections and ensure patient safety.",
                "Pharmacy stock update: Ibuprofen 200mg tablets are critically low, immediate reorder required for supply continuity.",
                "New admission: Patient Jane Doe, ID P003, admitted for elective knee surgery, scheduled for tomorrow morning."
            ]
            test_metadatas = [
                {"source": "patient_record", "patient_id": "P001", "record_date": "2023-11-01", "type": "diagnosis"},
                {"source": "drug_reference", "drug_name": "Paracetamol", "dose_unit": "mg", "route": "oral"},
                {"source": "hospital_policy", "policy_area": "visitation", "version": "1.2"},
                {"source": "patient_record", "patient_id": "P002", "record_date": "2023-10-26", "department": "ER", "type": "admission_summary"},
                {"source": "hospital_policy", "policy_area": "surgery", "topic": "infection_control", "department": "OR"},
                {"source": "pharmacy_log", "item": "Ibuprofen", "status": "low_stock", "location": "main_pharmacy"},
                {"source": "patient_record", "patient_id": "P003", "record_date": "2023-11-05", "type": "admission_note"}
            ]
            added_ids = await add_documents(test_texts, test_metadatas)
            print(f"Added {len(added_ids)} documents with IDs: {added_ids}")
            assert len(added_ids) == len(test_texts), "Should have added all documents."
            print("-" * 30)

            # 3. Search documents
            print("\n--- Test 3: Search Documents ---")
            search_query_1 = "what is the main illness of the patient?"
            results_1 = await search_documents(search_query_1, limit=2)
            print(f"Search results for '{search_query_1}':")
            for doc in results_1:
                print(f"  - ID: {doc.id}, Score: {doc.score:.4f}, Text: '{doc.text[:70]}...', Metadata: {doc.metadata}")
            assert any("diabetes mellitus" in r.text.lower() for r in results_1), "Should find diagnosis document."
            print("-" * 30)

            search_query_2 = "When can family members visit?"
            results_2 = await search_documents(search_query_2, limit=1)
            print(f"\nSearch results for '{search_query_2}':")
            for doc in results_2:
                print(f"  - ID: {doc.id}, Score: {doc.score:.4f}, Text: '{doc.text[:70]}...', Metadata: {doc.metadata}")
            assert any("visitors are allowed" in r.text.lower() for r in results_2), "Should find visitation policy."
            print("-" * 30)

            search_query_3 = "medication for pain"
            results_3 = await search_documents(search_query_3, limit=2)
            print(f"\nSearch results for '{search_query_3}':")
            for doc in results_3:
                print(f"  - ID: {doc.id}, Score: {doc.score:.4f}, Text: '{doc.text[:70]}...', Metadata: {doc.metadata}")
            assert any("paracetamol" in r.text.lower() or "ibuprofen" in r.text.lower() for r in results_3), "Should find drug info."
            print("-" * 30)

            # 4. Test search with min_score
            print("\n--- Test 4: Search with min_score ---")
            search_query_min_score = "diabetes"
            # Lower limit, expect 1 result if score is good
            results_min_score = await search_documents(search_query_min_score, limit=1, min_score=0.7)
            print(f"Search results for '{search_query_min_score}' with min_score=0.7:")
            for doc in results_min_score:
                print(f"  - ID: {doc.id}, Score: {doc.score:.4f}, Text: '{doc.text[:70]}...', Metadata: {doc.metadata}")
            assert any("diabetes mellitus" in r.text.lower() for r in results_min_score), "Should find diabetes document with min_score."
            assert len(results_min_score) <= 1, "Should respect limit."
            print("-" * 30)

            # 5. Test search with metadata filter
            print("\n--- Test 5: Search with metadata filter (patient_id: P002) ---")
            search_query_filter = "emergency admission details"
            filter_p002 = models.Filter(
                must=[
                    models.FieldCondition(
                        key="patient_id",
                        range=models.Range(
                            gte="P002",  # Qdrant supports range for strings alphabetically
                            lte="P002"
                        )
                    )
                ]
            )
            results_filter = await search_documents(search_query_filter, limit=5, filter_params=filter_p002)
            print(f"Search results for '{search_query_filter}' filtered by patient P002:")
            found_p002 = False
            for doc in results_filter:
                print(f"  - ID: {doc.id}, Score: {doc.score:.4f}, Text: '{doc.text[:70]}...', Metadata: {doc.metadata}")
                if doc.metadata.get("patient_id") == "P002":
                    found_p002 = True
            assert found_p002, "Should find document for patient P002."
            assert all(d.metadata.get("patient_id") == "P002" for d in results_filter), "All results should be for P002."
            print("-" * 30)

            # 6. Test search for an empty query
            print("\n--- Test 6: Empty query input ---")
            empty_query_results = await search_documents("", limit=1)
            print(f"Search results for empty query: {empty_query_results}")
            assert len(empty_query_results) == 0, "Empty query should return no results."
            print("-" * 30)

        except Exception as e:
            logger.exception(f"An error occurred during vector store testing: {e}")
            print(f"Test failed with error: {e}")
        finally:
            # 7. Clean up: Delete the test collection
            print("\n--- Test 7: Clean up collection ---")
            # Only attempt deletion if the Gemini API key was likely set, indicating real intent to test
            if settings.GEMINI_API_KEY != "YOUR_GEMINI_API_KEY_HERE":
                deletion_successful = await delete_collection()
                print(f"Collection '{settings.VECTOR_DB_COLLECTION_NAME}' deletion successful: {deletion_successful}")
            print("\n--- Vector Store Module Test End ---")

    asyncio.run(main_test_vector_store())
