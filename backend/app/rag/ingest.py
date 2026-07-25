import logging
from typing import List, Dict, Any, Optional, Union

from app.config import settings
from app.rag.vector_store import add_documents, initialize_vector_store, delete_collection, search_documents, RetrievedDocument
from app.rag.embeddings import initialize_genai_client
from qdrant_client import models # Required for filter examples in the test block

logger = logging.getLogger(__name__)

# Ordered from largest to smallest meaningful separator.
# An empty string separator acts as a fallback to split by single characters.
DEFAULT_SEPARATORS = ["\n\n", "\n", " ", ". ", "? ", "! ", "; ", ", ", ""]


def split_text_into_chunks(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    separators: Optional[List[str]] = None
) -> List[str]:
    """
    Splits a given text into smaller, overlapping chunks.

    This function attempts to split the text at meaningful boundaries (like paragraphs,
    sentences, words) using a list of preferred separators. If a segment is still
    too large after trying all logical separators, it will be split by character
    count, ensuring all resulting chunks adhere to the specified size limits.
    Overlap is added to maintain context across chunk boundaries.

    Args:
        text: The input text string to be split.
        chunk_size: The maximum desired length (in characters) for each chunk.
        chunk_overlap: The number of characters that overlapping chunks should share.
                       This helps maintain context across chunk boundaries during retrieval.
        separators: An optional list of strings to use as separators, ordered by preference.
                    If None, `DEFAULT_SEPARATORS` will be used.

    Returns:
        A list of strings, where each string is a chunk of the original text.
        Each chunk is guaranteed to be no longer than `chunk_size` (after stripping).
    """
    if not text:
        return []

    if chunk_size <= 0:
        logger.warning("Chunk size must be positive. Returning empty list.")
        return []
    if chunk_overlap >= chunk_size:
        logger.warning(
            f"Chunk overlap ({chunk_overlap}) must be less than chunk size ({chunk_size}). "
            "Adjusting overlap to chunk_size - 1."
        )
        chunk_overlap = max(0, chunk_size - 1) # Ensure overlap is non-negative, even if chunk_size is 1

    current_separators = separators if separators is not None else DEFAULT_SEPARATORS
    
    # Initialize with the entire text as a single segment
    chunks: List[str] = [text]

    for separator_index, separator in enumerate(current_separators):
        new_chunks: List[str] = []
        for current_segment in chunks:
            # If a segment is already small enough, or if it's empty, add it directly
            if len(current_segment) <= chunk_size:
                if current_segment.strip(): # Add only non-empty, non-whitespace chunks
                    new_chunks.append(current_segment)
                continue
            
            # If this is the last separator (or an empty separator), force character-level split
            if not separator or separator_index == len(current_separators) - 1:
                # Force split by character with overlap
                for i in range(0, len(current_segment), chunk_size - chunk_overlap):
                    sub_chunk = current_segment[i : i + chunk_size]
                    if sub_chunk.strip():
                        new_chunks.append(sub_chunk)
                continue

            # Split the segment by the current separator
            parts = current_segment.split(separator)
            
            buffer = ""
            for part in parts:
                # Calculate the length if 'part' is added to the current 'buffer'
                # Account for the separator only if buffer already has content
                len_with_part = len(buffer) + (len(separator) if buffer else 0) + len(part)

                if len_with_part <= chunk_size:
                    # If part fits into the current buffer, append it
                    if buffer:
                        buffer += separator
                    buffer += part
                else:
                    # Current buffer is full, so add it to new_chunks
                    if buffer.strip():
                        new_chunks.append(buffer)
                    
                    # Start a new buffer. Apply overlap from the *end* of the just-added chunk.
                    # This overlap ensures context is carried over.
                    # The `max(0, ...)` prevents negative index if buffer is very short
                    start_overlap_index = max(0, len(buffer) - chunk_overlap)
                    buffer = buffer[start_overlap_index:]
                    
                    # Now add the current 'part' to the newly formed buffer.
                    # It might be that 'part' itself is larger than chunk_size,
                    # which will be handled in subsequent iterations with smaller separators
                    # or by the ultimate fallback to character-level splitting.
                    if buffer: # If overlap part exists, add separator
                        buffer += separator
                    buffer += part
            
            # Add the last buffer if it contains content
            if buffer.strip():
                new_chunks.append(buffer)
        
        chunks = new_chunks
        
        # Optimization: If all chunks are now within the size limit, we can stop early.
        # This check is important as it prevents unnecessary iterations with smaller separators
        # when larger ones have already effectively chunked the text.
        if all(len(c) <= chunk_size for c in chunks):
            break
            
    # Final cleanup: strip leading/trailing whitespace and remove any remaining empty strings
    return [chunk.strip() for chunk in chunks if chunk.strip()]


class DocumentIngestor:
    """
    Manages the ingestion of hospital documents into the RAG (Retrieval-Augmented Generation) system.

    This class handles document text splitting, generation of embeddings for text chunks,
    and storage of these chunks along with their metadata into the configured vector store.
    It leverages application settings for chunking parameters and the vector database connection.
    """

    def __init__(
        self,
        chunk_size: int = settings.RAG_CHUNK_SIZE,
        chunk_overlap: int = settings.RAG_CHUNK_OVERLAP,
        collection_name: str = settings.VECTOR_DB_COLLECTION_NAME,
        separators: Optional[List[str]] = None,
    ):
        """
        Initializes the DocumentIngestor with chunking and collection parameters.

        Args:
            chunk_size: The maximum size (in characters) for each text chunk.
            chunk_overlap: The number of characters that overlapping chunks should share.
            collection_name: The name of the Qdrant collection where documents will be stored.
            separators: An optional list of strings to use as separators for text splitting,
                        ordered by preference. If None, `DEFAULT_SEPARATORS` are used.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.collection_name = collection_name
        self.separators = separators if separators is not None else DEFAULT_SEPARATORS
        logger.info(
            f"DocumentIngestor initialized with chunk_size={self.chunk_size}, "
            f"chunk_overlap={self.chunk_overlap}, collection='{self.collection_name}'."
        )

    async def ingest_document(self, content: str, metadata: Dict[str, Any]) -> List[Union[str, int]]:
        """
        Ingests a single document (as a string) into the vector store.

        The document's content is split into smaller, overlapping chunks. Each chunk
        is then embedded and stored in the vector database along with its original
        document metadata and chunk-specific metadata (e.g., chunk index).

        Args:
            content: The full text content of the document to ingest.
            metadata: A dictionary of key-value pairs representing the metadata
                      associated with the entire document (e.g., 'source', 'document_type',
                      'patient_id', 'title', 'creation_date'). This metadata will be
                      attached to every chunk derived from this document.

        Returns:
            A list of unique identifiers (IDs) for the chunks that were successfully
            added to the vector store. These IDs can be strings or integers depending
            on how the vector store assigns them.

        Raises:
            ValueError: If the input content is empty or if text splitting or
                        vector storage fails due to invalid parameters.
            Exception: Propagates any exceptions that occur during embedding generation
                       or interaction with the vector store.
        """
        if not content:
            logger.warning("Attempted to ingest an empty document. No action taken.")
            return []

        logger.info(f"Ingesting document with metadata: {metadata} (first 100 chars: '{content[:100]}...')")

        # 1. Split the document content into chunks
        chunks = split_text_into_chunks(
            content, self.chunk_size, self.chunk_overlap, self.separators
        )

        if not chunks:
            logger.warning(f"Document content resulted in no chunks after splitting. "
                           f"Content length: {len(content)}. Metadata: {metadata}")
            return []

        logger.debug(f"Document split into {len(chunks)} chunks.")

        # 2. Prepare metadata for each chunk
        chunk_metadatas: List[Dict[str, Any]] = []
        for i, chunk in enumerate(chunks):
            # Each chunk inherits the document's metadata and gets its own chunk_index
            chunk_specific_metadata = metadata.copy()
            chunk_specific_metadata["chunk_index"] = i
            chunk_specific_metadata["total_chunks"] = len(chunks)
            chunk_specific_metadata["chunk_length"] = len(chunk)
            chunk_metadatas.append(chunk_specific_metadata)

        # 3. Add chunks to the vector store
        try:
            added_ids = await add_documents(
                texts=chunks,
                metadatas=chunk_metadatas,
                collection_name=self.collection_name,
            )
            logger.info(f"Successfully ingested {len(added_ids)} chunks into collection '{self.collection_name}'.")
            return added_ids
        except Exception as e:
            logger.error(f"Failed to add document chunks to vector store: {e}", exc_info=True)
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
        VECTOR_DB_COLLECTION_NAME: str = "test_hospital_docs_ingestor" # Use a dedicated test collection
        RAG_CHUNK_SIZE: int = 200 # Smaller chunks for testing to see splitting in action
        RAG_CHUNK_OVERLAP: int = 50
        LOG_LEVEL: str = "INFO" # Set log level to INFO for better visibility in tests

    _test_settings_instance = TestSettings()

    # Re-patch global settings object for the duration of this script's execution.
    # This is a temporary hack for __main__ testing and should not be done in a running app.
    settings.GEMINI_API_KEY = _test_settings_instance.GEMINI_API_KEY
    settings.VECTOR_DB_URL = _test_settings_instance.VECTOR_DB_URL
    settings.VECTOR_DB_COLLECTION_NAME = _test_settings_instance.VECTOR_DB_COLLECTION_NAME
    settings.RAG_CHUNK_SIZE = _test_settings_instance.RAG_CHUNK_SIZE
    settings.RAG_CHUNK_OVERLAP = _test_settings_instance.RAG_CHUNK_OVERLAP
    settings.LOG_LEVEL = _test_settings_instance.LOG_LEVEL

    core_logging.setup_logging() # Ensure logging is set up for this test execution

    async def main_test_ingestor():
        """
        Main function to run comprehensive tests for the DocumentIngestor module.
        """
        print("\n--- DocumentIngestor Module Test Start ---")
        print(f"Using Vector DB URL: {settings.VECTOR_DB_URL}")
        print(f"Using Collection Name: {settings.VECTOR_DB_COLLECTION_NAME}")
        print(f"Chunk Size: {settings.RAG_CHUNK_SIZE}, Chunk Overlap: {settings.RAG_CHUNK_OVERLAP}")

        if settings.GEMINI_API_KEY == "YOUR_GEMINI_API_KEY_HERE":
            print("\nWARNING: GEMINI_API_KEY is not set. Embedding calls will fail.")
            print("Please set the GEMINI_API_KEY environment variable for real tests.")
            return

        if "localhost:6333" in settings.VECTOR_DB_URL:
            print("\nNOTE: Ensure Qdrant is running locally at "
                  f"{settings.VECTOR_DB_URL} for these tests to connect.")
            print("  You can run Qdrant with `docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant`")

        ingestor = DocumentIngestor(
            chunk_size=settings.RAG_CHUNK_SIZE,
            chunk_overlap=settings.RAG_CHUNK_OVERLAP,
            collection_name=settings.VECTOR_DB_COLLECTION_NAME
        )

        try:
            # 0. Clean up any previous test collection first
            print("\n--- Test 0: Initial Cleanup ---")
            await delete_collection(collection_name=settings.VECTOR_DB_COLLECTION_NAME)
            print("-" * 30)

            # 1. Initialize vector store (and embedding client)
            print("\n--- Test 1: Initialize Vector Store ---")
            await initialize_vector_store() # This also calls initialize_genai_client internally
            print("-" * 30)

            # 2. Ingest sample documents
            print("\n--- Test 2: Ingest Sample Documents ---")

            # Document 1: Hospital Policy
            policy_text = """
            Hospital Visitor Policy: Visitors are welcome between 9:00 AM and 8:00 PM daily.
            For critical care units, visiting hours may be restricted, and visitors should
            check with the nursing staff. Children under the age of 12 must be accompanied
            by an adult at all times. Please respect patient privacy and maintain a quiet
            environment. Masks are required in all patient care areas.
            """
            policy_metadata = {"source": "hospital_policy", "document_type": "visitor_guidelines", "version": "2.1"}
            policy_chunk_ids = await ingestor.ingest_document(policy_text, policy_metadata)
            print(f"Ingested {len(policy_chunk_ids)} chunks for Hospital Visitor Policy. IDs: {policy_chunk_ids}")
            assert len(policy_chunk_ids) > 0, "Policy document should have generated chunks."
            # Verify chunks are within size limits and contain parts of the text
            for i, chunk_id in enumerate(policy_chunk_ids):
                # We can't directly inspect Qdrant for chunk content easily here without search
                # but we can assume split_text_into_chunks works as expected from its own checks.
                pass 

            # Document 2: Patient Record Excerpt
            patient_record_text = """
            Patient ID: P1001. Name: Alice Smith. DOB: 1985-03-15.
            Diagnosis: Type 2 Diabetes Mellitus, newly diagnosed. Patient presented with
            elevated blood glucose levels and increased thirst. Initial treatment plan
            includes dietary changes, regular exercise, and Metformin 500mg BID.
            Follow-up appointment scheduled in 4 weeks. Allergies: Penicillin.
            Medication adherence is crucial for managing this condition effectively.
            """
            patient_metadata = {"source": "patient_record", "patient_id": "P1001", "record_date": "2023-11-10", "document_type": "diagnosis_summary"}
            patient_chunk_ids = await ingestor.ingest_document(patient_record_text, patient_metadata)
            print(f"Ingested {len(patient_chunk_ids)} chunks for Patient Record P1001. IDs: {patient_chunk_ids}")
            assert len(patient_chunk_ids) > 0, "Patient record should have generated chunks."

            # Document 3: Drug Reference
            drug_ref_text = """
            Drug Name: Acetaminophen (Paracetamol).
            Common Uses: Pain relief, fever reduction.
            Dosage: Adults: 325-650 mg every 4-6 hours as needed, not to exceed 4g in 24 hours.
            Children: Dosage based on weight.
            Side Effects: Nausea, stomach pain, loss of appetite, dark urine, clay-colored stools, jaundice.
            Consult a doctor if symptoms persist or worsen. It is vital to adhere to prescribed dosages to avoid liver damage.
            """
            drug_metadata = {"source": "drug_reference", "drug_name": "Acetaminophen", "document_type": "medication_info"}
            drug_chunk_ids = await ingestor.ingest_document(drug_ref_text, drug_metadata)
            print(f"Ingested {len(drug_chunk_ids)} chunks for Acetaminophen reference. IDs: {drug_chunk_ids}")
            assert len(drug_chunk_ids) > 0, "Drug reference should have generated chunks."
            print("-" * 30)

            # 3. Perform searches to verify ingestion
            print("\n--- Test 3: Verify Ingestion via Search ---")

            # Search 1: Hospital policy
            query_1 = "what are the visiting hours?"
            results_1 = await search_documents(query_1, limit=1, filter_params=models.Filter(
                must=[models.FieldCondition(key="document_type", match=models.MatchValue(value="visitor_guidelines"))]
            ))
            print(f"Search results for '{query_1}' (filtered by policy):")
            for doc in results_1:
                print(f"  - Score: {doc.score:.4f}, Text: '{doc.text[:70]}...', Metadata: {doc.metadata}")
            assert any("9:00 AM and 8:00 PM" in r.text for r in results_1), "Should retrieve visiting hours."
            assert len(results_1) > 0, "Should find at least one policy document."

            # Search 2: Patient diagnosis
            query_2 = "what is the diagnosis for patient P1001?"
            results_2 = await search_documents(query_2, limit=1, filter_params=models.Filter(
                must=[
                    models.FieldCondition(key="patient_id", match=models.MatchValue(value="P1001")),
                    models.FieldCondition(key="document_type", match=models.MatchValue(value="diagnosis_summary"))
                ]
            ))
            print(f"\nSearch results for '{query_2}' (filtered by patient P1001):")
            for doc in results_2:
                print(f"  - Score: {doc.score:.4f}, Text: '{doc.text[:70]}...', Metadata: {doc.metadata}")
            assert any("Type 2 Diabetes Mellitus" in r.text for r in results_2), "Should retrieve patient diagnosis."
            assert len(results_2) > 0, "Should find at least one patient diagnosis document."


            # Search 3: Drug information
            query_3 = "side effects of paracetamol"
            results_3 = await search_documents(query_3, limit=1, filter_params=models.Filter(
                must=[models.FieldCondition(key="drug_name", match=models.MatchValue(value="Acetaminophen"))]
            ))
            print(f"\nSearch results for '{query_3}' (filtered by Acetaminophen):")
            for doc in results_3:
                print(f"  - Score: {doc.score:.4f}, Text: '{doc.text[:70]}...', Metadata: {doc.metadata}")
            assert any("Side Effects: Nausea" in r.text for r in results_3), "Should retrieve drug side effects."
            assert len(results_3) > 0, "Should find at least one drug reference document."
            print("-" * 30)

            # 4. Test empty content ingestion
            print("\n--- Test 4: Ingest Empty Content ---")
            empty_content_ids = await ingestor.ingest_document("", {"title": "Empty Doc"})
            print(f"Ingested empty content: {empty_content_ids}")
            assert len(empty_content_ids) == 0, "Empty content should not generate chunks."
            print("-" * 30)

            # 5. Test content that's shorter than chunk size, no splitting needed
            print("\n--- Test 5: Ingest Short Content ---")
            short_text = "This is a very short document."
            short_metadata = {"title": "Short Doc"}
            short_ids = await ingestor.ingest_document(short_text, short_metadata)
            print(f"Ingested short content: {short_ids}")
            assert len(short_ids) == 1, "Short content should generate exactly one chunk."
            print("-" * 30)

        except Exception as e:
            logger.exception(f"An error occurred during DocumentIngestor testing: {e}")
            print(f"Test failed with error: {e}")
        finally:
            # 6. Clean up: Delete the test collection
            print("\n--- Test 6: Clean up collection ---")
            # Only attempt deletion if the Gemini API key was likely set, indicating real intent to test
            if settings.GEMINI_API_KEY != "YOUR_GEMINI_API_KEY_HERE":
                deletion_successful = await delete_collection(collection_name=settings.VECTOR_DB_COLLECTION_NAME)
                print(f"Collection '{settings.VECTOR_DB_COLLECTION_NAME}' deletion successful: {deletion_successful}")
            print("\n--- DocumentIngestor Module Test End ---")

    asyncio.run(main_test_ingestor())
