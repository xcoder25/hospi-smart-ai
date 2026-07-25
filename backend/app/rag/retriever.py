import logging
from typing import List, Optional, Dict, Any

from qdrant_client import models

from app.rag.vector_store import search_documents, RetrievedDocument, initialize_vector_store, add_documents, delete_collection
from app.config import settings

logger = logging.getLogger(__name__)


class RAGRetriever:
    """
    A class responsible for retrieving relevant documents from the vector store
    based on a query, utilizing the RAG (Retrieval-Augmented Generation) pattern.

    It acts as an abstraction layer over the underlying vector store operations,
    providing a simpler interface for agents to fetch contextual information.
    """

    def __init__(self):
        """
        Initializes the RAGRetriever.
        No explicit parameters are needed as it relies on global settings
        and the initialized Qdrant client from app.rag.vector_store.
        """
        logger.debug("RAGRetriever initialized.")

    async def retrieve(
        self,
        query: str,
        limit: int = 5,
        min_score: Optional[float] = None,
        metadata_filters: Optional[Dict[str, Any]] = None,
    ) -> List[RetrievedDocument]:
        """
        Retrieves relevant document chunks from the vector store based on a natural language query.

        This method generates an embedding for the query and searches the configured
        Qdrant collection for similar documents. Results can be limited by count,
        filtered by similarity score, and further refined by metadata.

        Args:
            query: The natural language query string to search for.
            limit: The maximum number of documents to retrieve. Defaults to 5.
            min_score: An optional minimum similarity score (0.0 to 1.0) for retrieved documents.
                       Documents with scores below this threshold will be excluded.
            metadata_filters: An optional dictionary of key-value pairs to filter documents by their metadata.
                              E.g., `{"patient_id": "P001", "source": "hospital_policy"}`.
                              Only documents matching all specified key-value pairs will be considered
                              using exact match (`MatchValue`) logic.

        Returns:
            A list of `RetrievedDocument` objects, ordered by relevance (highest score first).
            Returns an empty list if no relevant documents are found or an error occurs.

        Raises:
            Exception: Propagates exceptions from the underlying vector store search
                       (e.g., embedding generation failure, Qdrant connection issues).
        """
        if not query:
            logger.warning("Retrieve method called with an empty query. Returning empty list.")
            return []

        logger.info(f"Attempting to retrieve documents for query: '{query[:100]}...'")

        qdrant_filter: Optional[models.Filter] = None
        if metadata_filters:
            must_conditions = []
            for key, value in metadata_filters.items():
                # For simplicity, we'll use MatchValue for exact matches on key-value pairs.
                # If more advanced filtering is needed (e.g., ranges, full-text, geo-spatial),
                # the `metadata_filters` structure or this conversion logic would need
                # to be expanded, or agents would directly pass `qdrant_client.models.Filter`.
                must_conditions.append(
                    models.FieldCondition(
                        key=key,
                        match=models.MatchValue(value=value)
                    )
                )
            if must_conditions:
                qdrant_filter = models.Filter(must=must_conditions)
            logger.debug(f"Constructed Qdrant filter: {qdrant_filter.dict() if qdrant_filter else 'None'}")

        try:
            retrieved_docs = await search_documents(
                query_text=query,
                limit=limit,
                min_score=min_score,
                filter_params=qdrant_filter,
            )
            logger.info(f"Successfully retrieved {len(retrieved_docs)} documents for query '{query[:50]}...'.")
            return retrieved_docs
        except Exception as e:
            logger.error(f"Failed to retrieve documents for query '{query[:100]}...': {e}", exc_info=True)
            # Re-raise to allow higher-level error handling by the calling agent or workflow
            raise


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
        VECTOR_DB_COLLECTION_NAME: str = "test_hospital_docs_retriever" # Use a dedicated test collection
        LOG_LEVEL: str = "INFO" # Set log level to INFO for better visibility in tests

    _test_settings_instance = TestSettings()

    # Re-patch global settings object for the duration of this script's execution.
    # This is a temporary hack for __main__ testing and should not be done in a running app.
    settings.GEMINI_API_KEY = _test_settings_instance.GEMINI_API_KEY
    settings.VECTOR_DB_URL = _test_settings_instance.VECTOR_DB_URL
    settings.VECTOR_DB_COLLECTION_NAME = _test_settings_instance.VECTOR_DB_COLLECTION_NAME
    settings.LOG_LEVEL = _test_settings_instance.LOG_LEVEL

    core_logging.setup_logging() # Ensure logging is set up for this test execution

    async def main_test_retriever():
        """
        Main function to run comprehensive tests for the RAGRetriever module.
        """
        print("\n--- RAGRetriever Module Test Start ---")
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
            await delete_collection(collection_name=settings.VECTOR_DB_COLLECTION_NAME)
            print("-" * 30)

            # 1. Initialize vector store and ensure collection exists
            print("\n--- Test 1: Initialize Vector Store ---")
            await initialize_vector_store()
            print("-" * 30)

            # 2. Add test documents (reusing from vector_store's test)
            print("\n--- Test 2: Add Test Documents ---")
            test_texts = [
                "The patient's primary diagnosis is type 2 diabetes mellitus and hypertension.",
                "Administer 500mg of paracetamol every 4-6 hours for moderate pain relief. Do not exceed 4 doses per day.",
                "Hospital policy states visitors are allowed between 9 AM and 8 PM daily. Children under 12 must be accompanied by an adult.",
                "Detailed patient record from emergency admission on 2023-10-26, chief complaint was acute chest pain, no cardiac markers elevated. Patient ID: P002.",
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
            added_ids = await add_documents(test_texts, test_metadatas, collection_name=settings.VECTOR_DB_COLLECTION_NAME)
            print(f"Added {len(added_ids)} documents to collection '{settings.VECTOR_DB_COLLECTION_NAME}'.")
            assert len(added_ids) == len(test_texts), "Should have added all documents."
            print("-" * 30)

            # Instantiate the retriever
            retriever = RAGRetriever()

            # 3. Test basic retrieval
            print("\n--- Test 3: Basic Retrieval ---")
            query_1 = "what is the main illness of the patient?"
            results_1 = await retriever.retrieve(query_1, limit=2)
            print(f"Retrieval results for '{query_1}':")
            for doc in results_1:
                print(f"  - ID: {doc.id}, Score: {doc.score:.4f}, Text: '{doc.text[:70]}...', Metadata: {doc.metadata}")
            assert any("diabetes mellitus" in r.text.lower() for r in results_1), "Should find diagnosis document."
            assert len(results_1) <= 2, "Should respect limit."
            print("-" * 30)

            # 4. Test retrieval with min_score
            print("\n--- Test 4: Retrieval with min_score ---")
            query_2 = "hospital visiting hours"
            # Assuming this query will get a decent score for the policy document
            results_2 = await retriever.retrieve(query_2, limit=1, min_score=0.7)
            print(f"Retrieval results for '{query_2}' with min_score=0.7:")
            for doc in results_2:
                print(f"  - ID: {doc.id}, Score: {doc.score:.4f}, Text: '{doc.text[:70]}...', Metadata: {doc.metadata}")
            assert any("visitors are allowed" in r.text.lower() for r in results_2), "Should find visitation policy with min_score."
            assert len(results_2) <= 1, "Should respect limit."
            print("-" * 30)

            # 5. Test retrieval with metadata_filters
            print("\n--- Test 5: Retrieval with metadata_filters (patient_id: P002) ---")
            query_3 = "emergency room details"
            filter_p002 = {"patient_id": "P002"}
            results_3 = await retriever.retrieve(query_3, limit=5, metadata_filters=filter_p002)
            print(f"Retrieval results for '{query_3}' filtered by patient_id P002:")
            found_p002_doc = False
            for doc in results_3:
                print(f"  - ID: {doc.id}, Score: {doc.score:.4f}, Text: '{doc.text[:70]}...', Metadata: {doc.metadata}")
                if doc.metadata.get("patient_id") == "P002":
                    found_p002_doc = True
            assert found_p002_doc, "Should find document for patient P002 using metadata filter."
            assert all(d.metadata.get("patient_id") == "P002" for d in results_3), "All filtered results should be for P002."
            print("-" * 30)

            # 6. Test retrieval with multiple metadata_filters
            print("\n--- Test 6: Retrieval with multiple metadata_filters (source: patient_record, type: diagnosis) ---")
            query_4 = "patient's illness"
            filter_diagnosis = {"source": "patient_record", "type": "diagnosis"}
            results_4 = await retriever.retrieve(query_4, limit=1, metadata_filters=filter_diagnosis)
            print(f"Retrieval results for '{query_4}' filtered by source='patient_record' and type='diagnosis':")
            found_diagnosis_doc = False
            for doc in results_4:
                print(f"  - ID: {doc.id}, Score: {doc.score:.4f}, Text: '{doc.text[:70]}...', Metadata: {doc.metadata}")
                if doc.metadata.get("source") == "patient_record" and doc.metadata.get("type") == "diagnosis":
                    found_diagnosis_doc = True
            assert found_diagnosis_doc, "Should find diagnosis document with multiple filters."
            assert len(results_4) <= 1, "Should respect limit."
            print("-" * 30)

            # 7. Test empty query
            print("\n--- Test 7: Empty query input ---")
            empty_query_results = await retriever.retrieve("")
            print(f"Retrieval results for empty query: {empty_query_results}")
            assert len(empty_query_results) == 0, "Empty query should return no results."
            print("-" * 30)

        except Exception as e:
            logger.exception(f"An error occurred during RAGRetriever testing: {e}")
            print(f"Test failed with error: {e}")
        finally:
            # 8. Clean up: Delete the test collection
            print("\n--- Test 8: Clean up collection ---")
            # Only attempt deletion if the Gemini API key was likely set, indicating real intent to test
            if settings.GEMINI_API_KEY != "YOUR_GEMINI_API_KEY_HERE":
                deletion_successful = await delete_collection(collection_name=settings.VECTOR_DB_COLLECTION_NAME)
                print(f"Collection '{settings.VECTOR_DB_COLLECTION_NAME}' deletion successful: {deletion_successful}")
            print("\n--- RAGRetriever Module Test End ---")

    asyncio.run(main_test_retriever())
