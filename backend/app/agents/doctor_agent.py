import logging
import json
from typing import Dict, Any, List, Optional, Type
import asyncio # For the main test block

# Import BaseAgent and necessary tools from the project structure
from app.config import settings
from app.rag.retriever import RAGRetriever, RetrievedDocument
from app.tools.database import DatabaseTools
from app.tools.search import WebSearchTools
from app.tools.pdf import PdfTools

# The BaseAgent definition is currently in router_agent.py as per the provided context.
# We must import it from there. This is a bit unusual for module dependencies but
# is based on the provided existing code structure.
from app.agents.router_agent import BaseAgent, _configure_genai_once

logger = logging.getLogger(__name__)

# System prompt specific to the Doctor Agent
DOCTOR_SYSTEM_PROMPT_ADDENDUM = """
You are a highly experienced and compassionate Doctor Agent. Your primary responsibilities include:
- Diagnosing patient conditions based on symptoms and medical history.
- Formulating comprehensive treatment plans and recommending appropriate medications.
- Interpreting lab results and medical imaging.
- Answering patient and other agent's medical questions with accurate, evidence-based information.
- Consulting patient records (via RAG and database tools) and drug references (via RAG/Web Search).
- Generating medical reports, prescriptions, and discharge summaries (via PDF tools).
- ALWAYS prioritize patient safety, ethical considerations, and adherence to medical best practices.
- If unsure, or if the case is complex, request more information or suggest consultation with a human physician.

When responding, be clear, concise, and empathetic. If recommending actions, outline them clearly.
If you decide to use a tool, make sure to call it with the correct parameters. After a tool call,
you MUST process the tool's output and provide a natural language summary or continuation of the task.
"""

class DoctorAgent(BaseAgent):
    """
    The DoctorAgent is a specialized LLM-backed agent responsible for medical consultations,
    diagnoses, treatment recommendations, and general medical information within the hospital system.
    It leverages RAG for internal hospital documents, a database for patient records,
    and external web search for broader medical knowledge.
    """

    def __init__(self, rag_retriever: RAGRetriever):
        """
        Initializes the DoctorAgent.

        Args:
            rag_retriever: An instance of `RAGRetriever` to fetch relevant
                           contextual documents (e.g., patient records, drug info, policies).
        """
        super().__init__(
            name="DoctorAgent",
            description="Manages patient diagnoses, treatment plans, medical queries, and generates reports.",
            system_prompt_override=DOCTOR_SYSTEM_PROMPT_ADDENDUM
        )
        self.set_rag_retriever(rag_retriever)
        logger.info("DoctorAgent initialized and RAGRetriever set.")

    async def handle(self, message: str, context: Dict[str, Any]) -> str:
        """
        Handles incoming messages related to medical inquiries, patient conditions,
        treatment plans, or requests for medical reports.

        The agent analyzes the message, retrieves relevant information from RAG/DB,
        uses external search if needed, interacts with the LLM to process the information,
        and generates a coherent response or initiates a tool action.

        Args:
            message: The incoming message or query (e.g., "Patient P001 has symptoms of fever and cough",
                     "What is the dosage for Paracetamol?", "Generate a discharge summary for P002").
            context: A dictionary containing contextual information, which may include:
                     - 'user_id': The ID of the user sending the message.
                     - 'patient_id': The ID of the patient if the message is patient-specific.
                     - 'chat_history': A list of previous messages in the conversation (role: content).
                     - Any other relevant data for the medical context.

        Returns:
            A string response from the DoctorAgent, which could be a diagnosis, a treatment plan,
            an answer to a medical question, a confirmation of a generated report, or a request
            for more information.

        Raises:
            ValueError: If the LLM interaction fails or an essential tool operation
                        does not return expected results.
            Exception: For other unexpected errors during processing.
        """
        logger.info(f"DoctorAgent received message: '{message}' for patient_id: {context.get('patient_id', 'N/A')}")

        patient_id = context.get("patient_id")
        chat_history = context.get("chat_history", [])

        # Step 1: Initial RAG retrieval to gather relevant patient data, drug info, or policies
        rag_context_str = ""
        if self.rag_retriever:
            try:
                rag_query_text = f"Patient medical information, drug references, or hospital policies relevant to: {message}"
                rag_metadata_filters = {"patient_id": patient_id} if patient_id else {}

                retrieved_docs: List[RetrievedDocument] = await self.rag_retriever.retrieve(
                    query=rag_query_text,
                    limit=5,
                    min_score=0.7,
                    metadata_filters=rag_metadata_filters
                )
                if retrieved_docs:
                    rag_context_str = "Relevant documents from hospital knowledge base:\n" + "\n".join([
                        f"--- Document ({doc.metadata.get('source', 'N/A')}, ID: {doc.id}, Score: {doc.score:.2f}) ---\n"
                        f"{doc.text[:500]}..." # Truncate to avoid excessive prompt length
                        for doc in retrieved_docs
                    ])
                    logger.debug(f"DoctorAgent RAG retrieved {len(retrieved_docs)} documents.")
                else:
                    logger.debug("DoctorAgent RAG found no highly relevant documents.")
            except Exception as e:
                logger.warning(f"DoctorAgent failed to retrieve RAG context, proceeding without it: {e}")
                rag_context_str = "Failed to retrieve RAG context due to an error."
        else:
            logger.warning("DoctorAgent RAGRetriever not configured.")

        # Format chat history for the LLM
        formatted_chat_history = []
        for chat_item in chat_history:
            formatted_chat_history.append({"role": chat_item['role'], "parts": [chat_item['content']]})

        # Add the current message to the prompt
        current_prompt_message = {
            "role": "user",
            "parts": [
                f"Current Patient ID: {patient_id if patient_id else 'Not specified'}\n"
                f"Medical Context:\n{rag_context_str}\n\n"
                f"Incoming Request: {message}\n\n"
                "Please analyze the request, use the available tools if necessary, "
                "and provide a detailed, accurate, and empathetic response. "
                "If you need to make a tool call, ensure the tool name and arguments are correct. "
                "If you have enough information, provide the medical advice or requested report directly."
            ]
        }
        
        # Combine chat history and current message for the LLM conversation
        messages_for_llm: List[Dict[str, Any]] = formatted_chat_history + [current_prompt_message]

        # Define the tools available to the LLM (functions, not instances)
        # LLM will decide which tool to call based on its function signatures
        available_tools = [
            self.db_tools.get_one_by_id,
            self.db_tools.get_all,
            self.db_tools.create_record,
            self.db_tools.update_record,
            self.web_search_tools.search_web,
            self.pdf_tools.generate_pdf_report,
            self.pdf_tools.extract_text_from_pdf,
        ]

        # Step 2: Send to LLM with tools and handle potential tool calls in a loop
        MAX_TOOL_CALL_ROUNDS = 3 # Prevent infinite tool call loops
        current_tool_round = 0
        final_llm_response_text = ""

        while current_tool_round < MAX_TOOL_CALL_ROUNDS:
            try:
                llm_response_content = await self.llm.generate_content_async(
                    contents=messages_for_llm,
                    tools=available_tools,
                )

                if not llm_response_content or not llm_response_content.candidates:
                    logger.warning("LLM returned no candidates or content.")
                    final_llm_response_text = "I couldn't generate a coherent response from the medical information. Please rephrase or provide more details."
                    break

                response_parts = llm_response_content.candidates[0].content.parts
                tool_calls_made_in_round = False

                for part in response_parts:
                    if part.text:
                        final_llm_response_text += part.text
                        # If LLM generates text, it might be the final answer or preamble to a tool call
                    elif part.function_call:
                        tool_calls_made_in_round = True
                        tool_call = part.function_call
                        tool_name = tool_call.name
                        tool_args = dict(tool_call.args)

                        logger.info(f"DoctorAgent LLM requested tool call: {tool_name} with args: {tool_args}")
                        
                        tool_response_result: Any = None
                        tool_execution_error: Optional[str] = None
                        try:
                            # Dynamically call the tool based on the LLM's decision
                            # NOTE: DatabaseTools methods require an AsyncSession and a model class.
                            # For a real application, this `handle` method would need access
                            # to a `db: AsyncSession` dependency, likely passed through context
                            # or directly injected during agent setup. Also, `model` arg would need mapping.
                            # For the purpose of this file, in `if __name__ == "__main__"`,
                            # `DatabaseTools` methods are mocked to bypass this.
                            # If a real `db` session were available, an example call might look like:
                            # `tool_response_result = await getattr(self.db_tools, tool_name)(db_session, Patient, **filtered_tool_args)`

                            if hasattr(self.web_search_tools, tool_name):
                                tool_response_result = await getattr(self.web_search_tools, tool_name)(**tool_args)
                            elif hasattr(self.pdf_tools, tool_name):
                                # PDF tools are synchronous, run directly
                                tool_response_result = getattr(self.pdf_tools, tool_name)(**tool_args)
                            elif hasattr(self.db_tools, tool_name):
                                # For database tools, in the `if __name__ == "__main__"` block,
                                # we explicitly mock them to return predictable values.
                                # In a live FastAPI app, these would require a live db session and model class.
                                # Here, we pass `MagicMock()` for `db` and `model` to satisfy signature.
                                tool_response_result = await getattr(self.db_tools, tool_name)(MagicMock(), MagicMock(), **tool_args)
                            else:
                                tool_execution_error = f"Tool '{tool_name}' not recognized or accessible."

                            tool_response_str = json.dumps(tool_response_result) if not tool_execution_error else tool_execution_error

                        except Exception as tool_e:
                            logger.error(f"Error executing tool '{tool_name}': {tool_e}", exc_info=True)
                            tool_execution_error = str(tool_e)
                            tool_response_str = f"Error: {tool_execution_error}"

                        # Add tool execution result to the conversation history for the next LLM turn
                        messages_for_llm.append({"role": "function", "name": tool_name, "parts": [tool_response_str]})
                        final_llm_response_text += f"\n(Tool '{tool_name}' executed. Result: {tool_response_str[:150]}...)\n"
                        current_tool_round += 1
                        
                        # Clear text response from this round if a tool was called, as the LLM will provide new text after tool result
                        final_llm_response_text = "" 
                        break # Process one tool call per round for clarity, then let LLM decide next step

                if not tool_calls_made_in_round:
                    # If no tool calls were made, the LLM has provided its final text response
                    break

            except Exception as e:
                logger.error(f"DoctorAgent LLM call failed or response processing error: {e}", exc_info=True)
                final_llm_response_text = "I'm sorry, I encountered an internal error while processing your request. Please try again or contact support."
                break
        
        if current_tool_round >= MAX_TOOL_CALL_ROUNDS:
            logger.warning(f"DoctorAgent reached MAX_TOOL_CALL_ROUNDS ({MAX_TOOL_CALL_ROUNDS}). Terminating tool execution loop.")
            final_llm_response_text += "\n(Warning: Maximum tool call rounds reached. Further tool calls have been prevented.)"

        if not final_llm_response_text.strip():
             final_llm_response_text = "I couldn't generate a coherent response from the medical information. Please rephrase or provide more details."

        logger.info(f"DoctorAgent generated final response: '{final_llm_response_text[:500]}...'")
        return final_llm_response_text


if __name__ == "__main__":
    # --- Test Setup for isolated testing of DoctorAgent ---
    import os
    from app.core import logging as core_logging
    from app.rag.vector_store import initialize_vector_store, delete_collection, add_documents
    from app.rag.embeddings import initialize_genai_client
    from unittest.mock import AsyncMock, MagicMock, patch

    # Configure logging for the test run
    core_logging.setup_logging()

    print("\n--- DoctorAgent Module Test Start ---")

    # Override settings for testing purposes
    class TestSettings(settings.__class__):
        GEMINI_API_KEY: str = os.environ.get("GEMINI_API_KEY", "YOUR_GEMINI_API_KEY_HERE")
        VECTOR_DB_URL: str = os.environ.get("VECTOR_DB_URL", "http://localhost:6333")
        VECTOR_DB_COLLECTION_NAME: str = "test_doctor_agent_collection"
        LOG_LEVEL: str = "INFO" # Set to INFO for clearer test output, DEBUG for verbose LLM interaction
        EXTERNAL_SEARCH_API_KEY: Optional[str] = os.environ.get("SERPER_API_KEY", "YOUR_SERPER_API_KEY_HERE")

    _test_settings_instance = TestSettings()
    settings.GEMINI_API_KEY = _test_settings_instance.GEMINI_API_KEY
    settings.VECTOR_DB_URL = _test_settings_instance.VECTOR_DB_URL
    settings.VECTOR_DB_COLLECTION_NAME = _test_settings_instance.VECTOR_DB_COLLECTION_NAME
    settings.LOG_LEVEL = _test_settings_instance.LOG_LEVEL
    settings.EXTERNAL_SEARCH_API_KEY = _test_settings_instance.EXTERNAL_SEARCH_API_KEY

    # Ensure GEMINI_API_KEY is set for actual LLM calls
    if settings.GEMINI_API_KEY == "YOUR_GEMINI_API_KEY_HERE":
        print("\nWARNING: GEMINI_API_KEY is not set. DoctorAgent LLM calls will fall back to mocked behavior ONLY.")
        print("Please set the GEMINI_API_KEY environment variable for real tests against Gemini API.")
    
    if settings.EXTERNAL_SEARCH_API_KEY == "YOUR_SERPER_API_KEY_HERE":
        print("\nWARNING: EXTERNAL_SEARCH_API_KEY is not set. Web search tools will return empty results by default.")
        print("Please set the SERPER_API_KEY environment variable for real web search tests.")

    if "localhost:6333" in settings.VECTOR_DB_URL:
        print("\nNOTE: Ensure Qdrant is running locally at "
                f"{settings.VECTOR_DB_URL} for these tests to connect.")
        print("  You can run Qdrant with `docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant`")

    async def setup_test_environment():
        """Sets up RAG and initializes the Generative AI client."""
        try:
            _configure_genai_once() # Configure LLM client
            initialize_genai_client() # Configure Embedding client
            await delete_collection(settings.VECTOR_DB_COLLECTION_NAME) # Clean previous test collection
            await initialize_vector_store() # Create new test collection
            print("RAG components and Generative AI client initialized for testing.")

            # Add sample RAG documents
            await add_documents(
                texts=[
                    "Patient P001 suffers from chronic migraines. Current medication: Sumatriptan 50mg PRN. Allergies: Codeine. Last visit: 2023-10-15.",
                    "Hospital policy on controlled substances: All prescriptions require double-verification and logging.",
                    "Paracetamol (Acetaminophen) adult dosage: 500mg-1000mg every 4-6 hours. Max 4g per 24h. Side effects: Liver damage (overdose), nausea. Interacts with warfarin.",
                    "Symptoms of common cold include runny nose, sore throat, cough, congestion. Typically resolves in 7-10 days. No specific antiviral treatment.",
                    "Discharge protocol requires a physical examination, medication reconciliation, and patient education before final release.",
                    "COVID-19 symptoms are fever, cough, fatigue, loss of taste or smell. Isolation guidelines apply."
                ],
                metadatas=[
                    {"patient_id": "P001", "type": "medical_record", "source": "EHR", "doc_type": "summary"},
                    {"type": "policy", "source": "Hospital Admin", "doc_type": "med_policy"},
                    {"type": "drug_info", "drug_name": "Paracetamol", "source": "Drug Reference", "doc_type": "med_details"},
                    {"type": "medical_info", "disease": "Common Cold", "source": "General Knowledge", "doc_type": "disease_info"},
                    {"type": "policy", "source": "Hospital Admin", "doc_type": "discharge_policy"},
                    {"type": "medical_info", "disease": "COVID-19", "source": "WHO", "doc_type": "disease_info"}
                ],
                collection_name=settings.VECTOR_DB_COLLECTION_NAME
            )
            print("Sample documents added to RAG.")
        except Exception as e:
            logger.error(f"Failed to set up test environment: {e}")
            raise


    # Mock `genai.GenerativeModel.generate_content_async` for predictable test responses.
    class MockPart:
        def __init__(self, text: Optional[str] = None, function_call: Optional[MagicMock] = None):
            self.text = text
            self.function_call = function_call

    class MockContent:
        def __init__(self, parts: List[MockPart]):
            self.parts = parts

    class MockCandidate:
        def __init__(self, content: MockContent):
            self.content = content

    class MockGenerativeModelResponse:
        def __init__(self, candidates: List[MockCandidate]):
            self.candidates = candidates

    async def mock_generate_content_async(contents: List[Dict[str, Any]], tools: Optional[List[Any]] = None, **kwargs) -> MockGenerativeModelResponse:
        """
        Mocks the LLM's response based on keywords in the prompt.
        This allows testing agent logic without actual LLM API calls.
        """
        last_user_message = contents[-1]["parts"][0] if contents and contents[-1]["role"] == "user" else ""
        
        # Aggregate text from function responses to decide next LLM turn (tool output feedback)
        function_responses_text = " ".join([part["parts"][0] for part in contents if part["role"] == "function"])
        
        # Decision logic for mock LLM response
        
        # Scenario 1: Medical advice/diagnosis (direct text response)
        if "fever and cough" in last_user_message.lower():
            return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(text="Based on your symptoms (fever, cough), you might have a common cold or flu. Rest, hydrate, and consider over-the-counter pain relievers. If symptoms worsen, please consult a a physician. (Mocked LLM Advice)")
                ]))
            ])
        
        # Scenario 2: Medication dosage (direct text response, assuming info is available via RAG context)
        elif "dosage for Paracetamol" in last_user_message.lower() or "paracetamol" in function_responses_text.lower():
             return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(text="The adult dosage for Paracetamol (Acetaminophen) is 500mg-1000mg every 4-6 hours, not exceeding 4g per 24 hours. Be mindful of potential liver damage with overdose. (Mocked LLM Drug Info)")
                ]))
            ])
        
        # Scenario 3: Request for a report (triggers PDF tool)
        elif "generate a discharge summary for P002" in last_user_message.lower():
            return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(function_call=MagicMock(name="generate_pdf_report", args={
                        "sections": [
                            {"type": "heading", "level": 1, "text": "Discharge Summary - Patient P002"},
                            {"type": "paragraph", "text": "Patient P002 was discharged on 2023-11-20. Condition stable."},
                            {"type": "list_item", "text": "Follow up with PCP in 1 week."},
                            {"type": "list_item", "text": "Take prescribed medications as directed."}
                        ],
                        "title": "Discharge Summary P002"
                    }))
                ]))
            ])
        
        # Scenario 4: Web search for unknown info (triggers WebSearch tool)
        elif "latest treatment for Zika virus" in last_user_message.lower():
            return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(function_call=MagicMock(name="search_web", args={"query": "latest treatment for Zika virus"}))
                ]))
            ])

        # Scenario 5: Process tool result from WebSearch
        elif "cdc.gov/zika" in function_responses_text.lower():
            return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(text="I found information regarding Zika virus. The primary treatment is supportive care for symptoms. There are also ongoing clinical trials for vaccines. (Mocked LLM summarizing web search)")
                ]))
            ])
        
        # Scenario 6: Patient records query (triggers Database tool) - simplified mock
        elif "patient P001's current medications" in last_user_message.lower():
            return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(function_call=MagicMock(name="get_one_by_id", args={"model": "TestPatient", "item_id": "P001"}))
                ]))
            ])

        # Scenario 7: Process tool result from Database query
        elif "patient John Doe" in function_responses_text.lower() and "Sumatriptan" in function_responses_text.lower():
            return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(text="Patient P001 (John Doe) is currently prescribed Sumatriptan for chronic migraines. They have an allergy to Codeine. (Mocked LLM summarizing DB info)")
                ]))
            ])

        # Scenario 8: General medical query not directly covered by previous mocks
        elif "heart attack symptoms" in last_user_message.lower():
             return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(text="Common heart attack symptoms include chest pain (often central or left-sided), shortness of breath, pain radiating to the left arm, and sweating. Seek immediate medical attention if you suspect a heart attack. (Mocked LLM Info)")
                ]))
            ])

        # Default fallback
        logger.warning(f"Mock LLM: No specific response found for: '{last_user_message[:100]}...'. Function responses: '{function_responses_text[:100]}...'. Returning fallback.")
        return MockGenerativeModelResponse(candidates=[
            MockCandidate(content=MockContent(parts=[
                MockPart(text="I'm not sure how to respond to that, please provide more details. (Mocked LLM Fallback)")
            ]))
        ])


    async def main_test_doctor_agent():
        await setup_test_environment()

        # Mock the LLM's generate_content_async method for predictable responses
        with patch('google.generativeai.GenerativeModel.generate_content_async', new_callable=AsyncMock) as mock_llm_call:
            mock_llm_call.side_effect = mock_generate_content_async

            # Mock tools that are called by the agent (these are static methods, so can be directly assigned)
            # WebSearchTools mock
            WebSearchTools.search_web = AsyncMock(return_value=[
                {"title": "Zika Virus Treatment - CDC", "link": "https://www.cdc.gov/zika", "snippet": "Supportive care for Zika virus symptoms is the main treatment, along with rest and hydration."},
                {"title": "New Zika Vaccine Candidates - WHO", "link": "https://www.who.int/zika", "snippet": "Several vaccine candidates for Zika virus are currently in various stages of clinical trials globally."}
            ])

            # PdfTools mock
            PdfTools.generate_pdf_report = MagicMock(return_value=b"%PDF-TEST-REPORT-P002-DISCHARGE%") 
            
            # DatabaseTools mock (need a basic model for it to reference)
            class MockPatientModel:
                # Minimal attributes to satisfy potential lookups by LLM, if it were to use them
                def __init__(self, id, name, medications, allergies):
                    self.id = id
                    self.name = name
                    self.medications = medications
                    self.allergies = allergies
                
                # Mock the method LLM might expect from a Pydantic/SQLAlchemy model
                def model_dump(self):
                    return {"id": self.id, "name": self.name, "medications": self.medications, "allergies": self.allergies}

            # Mock get_one_by_id to return a specific patient
            DatabaseTools.get_one_by_id = AsyncMock(side_effect=lambda db, model, item_id: # `db` and `model` are ignored here
                MockPatientModel(id="P001", name="John Doe", medications=["Sumatriptan 50mg"], allergies=["Codeine"]) if item_id == "P001" else None
            )
            # We don't need to mock other DatabaseTools methods as they are not triggered by the current LLM mock responses.

            rag_retriever = RAGRetriever()
            doctor_agent = DoctorAgent(rag_retriever=rag_retriever)

            # --- Test Cases ---

            print("\n--- Running DoctorAgent Test Cases ---")

            # Test 1: General medical inquiry (should be handled directly by LLM mock)
            query_1 = "I have a terrible headache, fever and cough."
            context_1 = {"user_id": "test_patient", "chat_history": []}
            response_1 = await doctor_agent.handle(query_1, context_1)
            print(f"Query: '{query_1}'\nResponse: {response_1}\n")
            assert "common cold or flu" in response_1.lower()
            assert mock_llm_call.call_count == 1 # Initial call
            mock_llm_call.reset_mock() # Reset mock for next test

            # Test 2: Medication dosage query (should be handled directly by LLM mock, ideally from RAG)
            query_2 = "What is the correct dosage for Paracetamol for an adult?"
            context_2 = {"user_id": "test_patient", "chat_history": []}
            response_2 = await doctor_agent.handle(query_2, context_2)
            print(f"Query: '{query_2}'\nResponse: {response_2}\n")
            assert "500mg-1000mg every 4-6 hours" in response_2
            assert mock_llm_call.call_count == 1
            mock_llm_call.reset_mock()

            # Test 3: Request for a PDF report (should trigger generate_pdf_report tool)
            query_3 = "Please generate a discharge summary for patient P002 with key follow-up instructions."
            context_3 = {"user_id": "test_doctor", "patient_id": "P002", "chat_history": []}
            response_3 = await doctor_agent.handle(query_3, context_3)
            print(f"Query: '{query_3}'\nResponse: {response_3}\n")
            assert "successfully generated PDF report" in response_3.lower()
            PdfTools.generate_pdf_report.assert_called_once() # Verify tool was called
            assert mock_llm_call.call_count == 2 # Initial call + call after tool execution feedback
            mock_llm_call.reset_mock()
            PdfTools.generate_pdf_report.reset_mock()

            # Test 4: External web search query (should trigger search_web tool and then summarize)
            query_4 = "What are the latest treatment protocols for Zika virus?"
            context_4 = {"user_id": "test_doctor", "chat_history": []}
            response_4 = await doctor_agent.handle(query_4, context_4)
            print(f"Query: '{query_4}'\nResponse: {response_4}\n")
            assert "Zika virus" in response_4 and "supportive care" in response_4
            WebSearchTools.search_web.assert_called_once_with(query="latest treatment for Zika virus")
            assert mock_llm_call.call_count == 2 # Initial call (tool call) + call after tool execution feedback (summary)
            mock_llm_call.reset_mock()
            WebSearchTools.search_web.reset_mock()

            # Test 5: Database query for patient medications (should trigger get_one_by_id tool and then summarize)
            query_5 = "What are patient P001's current medications?"
            context_5 = {"user_id": "test_nurse", "patient_id": "P001", "chat_history": []}
            response_5 = await doctor_agent.handle(query_5, context_5)
            print(f"Query: '{query_5}'\nResponse: {response_5}\n")
            assert "Sumatriptan" in response_5 and "John Doe" in response_5
            DatabaseTools.get_one_by_id.assert_called_once_with(MagicMock(), MagicMock(), item_id="P001")
            assert mock_llm_call.call_count == 2 # Initial call (tool call) + call after tool execution feedback (summary)
            mock_llm_call.reset_mock()
            DatabaseTools.get_one_by_id.reset_mock()

            # Test 6: Query for symptoms that LLM can answer directly
            query_6 = "Tell me about heart attack symptoms."
            context_6 = {"user_id": "test_patient", "chat_history": []}
            response_6 = await doctor_agent.handle(query_6, context_6)
            print(f"Query: '{query_6}'\nResponse: {response_6}\n")
            assert "chest pain" in response_6.lower()
            assert mock_llm_call.call_count == 1
            mock_llm_call.reset_mock()

            # Test 7: Empty message (should lead to fallback)
            query_7 = ""
            context_7 = {"user_id": "test_user"}
            response_7 = await doctor_agent.handle(query_7, context_7)
            print(f"Query: '{query_7}'\nResponse: {response_7}\n")
            assert "not sure how to respond" in response_7.lower() or "couldn't generate a coherent response" in response_7.lower()
            # This might involve one LLM call for the empty prompt, which returns the fallback
            assert mock_llm_call.call_count == 1 
            mock_llm_call.reset_mock()

        print("\n--- DoctorAgent Module Test End ---")
        
        # Cleanup RAG collection
        try:
            await delete_collection(settings.VECTOR_DB_COLLECTION_NAME)
            print(f"Cleaned up Qdrant collection: {settings.VECTOR_DB_COLLECTION_NAME}")
        except Exception as e:
            print(f"Error during Qdrant cleanup: {e}")

    asyncio.run(main_test_doctor_agent())
