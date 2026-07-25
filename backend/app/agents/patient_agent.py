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

# System prompt specific to the Patient Agent
PATIENT_SYSTEM_PROMPT_ADDENDUM = """
You are a supportive and informative Patient Agent in a hospital multi-agent system. Your primary responsibilities include:
- Assisting patients with managing their profiles, appointments, and personal health records.
- Providing general information about hospital services, patient rights, and billing inquiries.
- Helping patients understand their medical information (e.g., explaining lab results, medication instructions) in an accessible way.
- Facilitating communication with other agents (e.g., Doctor, Lab, Pharmacy) based on patient requests.
- Consulting patient records (via database and RAG), hospital policies (via RAG), and general health information (via Web Search).
- Generating patient summaries, appointment confirmations, or billing statements (via PDF tools).
- ALWAYS prioritize patient privacy, clarity of information, and empathetic communication.
- If a medical question is complex, or requires a professional diagnosis, advise the patient to consult a Doctor Agent or a human physician.

When responding, be clear, reassuring, and easy to understand. Empower patients with information.
If you decide to use a tool, make sure to call it with the correct parameters. After a tool call,
you MUST process the tool's output and provide a natural language summary or continuation of the task.
"""

class PatientAgent(BaseAgent):
    """
    The PatientAgent is a specialized LLM-backed agent designed to assist patients
    directly with their administrative and informational needs within the hospital system.
    It serves as a patient's primary point of contact for managing personal information,
    appointments, accessing health records, and understanding general medical advice.
    It leverages RAG for patient-specific records and hospital policies, a database
    for profile and appointment management, and external web search for broader health topics.
    """

    def __init__(self, rag_retriever: RAGRetriever):
        """
        Initializes the PatientAgent.

        Args:
            rag_retriever: An instance of `RAGRetriever` to fetch relevant
                           contextual documents (e.g., patient's past records,
                           hospital service descriptions, patient education materials).
        """
        super().__init__(
            name="PatientAgent",
            description="Manages patient profiles, appointments, personal health records, and provides general patient information.",
            system_prompt_override=PATIENT_SYSTEM_PROMPT_ADDENDUM
        )
        self.set_rag_retriever(rag_retriever)
        logger.info("PatientAgent initialized and RAGRetriever set.")

    async def handle(self, message: str, context: Dict[str, Any]) -> str:
        """
        Handles incoming messages related to patient profile management, appointment scheduling,
        health record inquiries, general health information, or requests for patient documents.

        The agent analyzes the message, retrieves relevant information from RAG/DB,
        uses external search if needed, interacts with the LLM to process the information,
        and generates a coherent response or initiates a tool action.

        Args:
            message: The incoming message or query (e.g., "Update my phone number",
                     "Schedule an appointment for check-up", "What are my lab results?",
                     "How do I prepare for surgery?", "Generate a billing statement").
            context: A dictionary containing contextual information, which may include:
                     - 'user_id': The ID of the user sending the message (typically the patient themselves).
                     - 'patient_id': The ID of the patient if the message is patient-specific.
                     - 'chat_history': A list of previous messages in the conversation (role: content).
                     - 'db_session': An optional SQLAlchemy AsyncSession for direct database operations.
                                     (Note: For isolated testing in `if __name__ == "__main__"`,
                                     this is mocked. In a live FastAPI app, it would be passed.)
                     - Any other relevant data for the patient's context.

        Returns:
            A string response from the PatientAgent, which could be a confirmation of an update,
            appointment details, health information, a patient document, or a request for more information.

        Raises:
            ValueError: If the LLM interaction fails or an essential tool operation
                        does not return expected results.
            Exception: For other unexpected errors during processing.
        """
        logger.info(f"PatientAgent received message: '{message}' for patient_id: {context.get('patient_id', 'N/A')}")

        patient_id = context.get("patient_id") # This should be the current user's patient_id
        chat_history = context.get("chat_history", [])
        db_session = context.get("db_session") # Use provided session or mock for tests

        if not patient_id:
            logger.warning("PatientAgent received message without a patient_id in context. Cannot retrieve patient-specific data.")
            # For this agent, `patient_id` is often crucial.
            return "I need your patient ID to access your personal records or manage your appointments. Please provide it if you wish to proceed with patient-specific actions."

        # Step 1: Initial RAG retrieval to gather relevant patient data, appointment policies, education materials
        rag_context_str = ""
        if self.rag_retriever:
            try:
                rag_query_text = f"Patient {patient_id}'s medical history, appointments, hospital policies, or general health info relevant to: {message}"
                rag_metadata_filters = {"patient_id": patient_id} # Filter by current patient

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
                    logger.debug(f"PatientAgent RAG retrieved {len(retrieved_docs)} documents for P{patient_id}.")
                else:
                    logger.debug(f"PatientAgent RAG found no highly relevant documents for P{patient_id}.")
            except Exception as e:
                logger.warning(f"PatientAgent failed to retrieve RAG context for P{patient_id}, proceeding without it: {e}")
                rag_context_str = "Failed to retrieve RAG context due to an error."
        else:
            logger.warning("PatientAgent RAGRetriever not configured.")

        # Format chat history for the LLM
        formatted_chat_history = []
        for chat_item in chat_history:
            formatted_chat_history.append({"role": chat_item['role'], "parts": [chat_item['content']]})

        # Add the current message to the prompt
        current_prompt_message = {
            "role": "user",
            "parts": [
                f"Your Patient ID: {patient_id}\n"
                f"Patient Context (Your Records, Hospital Info, General Health):\n{rag_context_str}\n\n"
                f"Incoming Request: {message}\n\n"
                "Please analyze the request. Use the available tools if necessary to update patient profile, "
                "manage appointments, retrieve records, get general health information, or generate documents. "
                "Then, provide a detailed, accurate, and empathetic response. "
                "If you need to make a tool call, ensure the tool name and arguments are correct. "
                "If you have enough information, provide the patient-related information or confirm the action directly."
            ]
        }
        
        # Combine chat history and current message for the LLM conversation
        messages_for_llm: List[Dict[str, Any]] = formatted_chat_history + [current_prompt_message]

        # Define the tools available to the LLM (functions, not instances)
        available_tools = [
            self.db_tools.get_one_by_id,  # To retrieve patient profile, appointment details
            self.db_tools.update_record,  # To update patient profile, appointment status
            self.db_tools.get_all,        # To retrieve all appointments, all lab results, all billing statements
            self.db_tools.create_record,  # To schedule new appointments (conceptual: create an Appointment record)
            self.web_search_tools.search_web, # For general health information, insurance FAQs
            self.pdf_tools.generate_pdf_report, # To generate patient summaries, billing statements, appointment confirmations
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
                    final_llm_response_text = "I couldn't generate a coherent response from the available information. Please rephrase or provide more details."
                    break

                response_parts = llm_response_content.candidates[0].content.parts
                tool_calls_made_in_round = False

                for part in response_parts:
                    if part.text:
                        final_llm_response_text += part.text
                    elif part.function_call:
                        tool_calls_made_in_round = True
                        tool_call = part.function_call
                        tool_name = tool_call.name
                        tool_args = dict(tool_call.args)

                        logger.info(f"PatientAgent LLM requested tool call: {tool_name} with args: {tool_args}")
                        
                        tool_response_result: Any = None
                        tool_execution_error: Optional[str] = None
                        try:
                            # Dynamically call the tool based on the LLM's decision
                            # NOTE: DatabaseTools methods require an AsyncSession and a model class.
                            # For isolated testing, we use `MagicMock()` for `db_session` and a dummy model.
                            # In a live FastAPI app, `db_session` from context should be used.
                            mock_db_session = db_session if db_session else MagicMock()
                            
                            # Placeholder for a real SQLAlchemy model mapping.
                            # LLM typically specifies model name as a string, e.g., 'PatientProfile', 'Appointment', 'BillingStatement'.
                            # In a real system, you'd have a lookup like `model_mapping[tool_args.pop('model')]`.
                            mock_model_class = MagicMock() 
                            if 'model' in tool_args: # Remove model string, pass a mock for testing
                                model_name_for_tool = tool_args.pop('model')
                                logger.debug(f"LLM specified model for tool: {model_name_for_tool}")

                            if hasattr(self.web_search_tools, tool_name):
                                tool_response_result = await getattr(self.web_search_tools, tool_name)(**tool_args)
                            elif hasattr(self.pdf_tools, tool_name):
                                tool_response_result = self.pdf_tools.generate_pdf_report(**tool_args)
                            elif hasattr(self.db_tools, tool_name):
                                # Pass mock_db_session and mock_model_class to the database tools
                                # Assuming 'item_id' will match the patient_id from context for patient-specific calls
                                if 'item_id' in tool_args and tool_args['item_id'] == patient_id:
                                     tool_response_result = await getattr(self.db_tools, tool_name)(mock_db_session, mock_model_class, **tool_args)
                                # For 'create_record' or 'get_all' without specific item_id, still pass patient_id if available for context
                                elif tool_name == 'create_record' and 'data' in tool_args and patient_id:
                                    tool_args['data']['patient_id'] = patient_id # Ensure new record is linked to patient
                                    tool_response_result = await getattr(self.db_tools, tool_name)(mock_db_session, mock_model_class, **tool_args)
                                elif tool_name == 'get_all' and 'filters' not in tool_args and patient_id: # Add patient_id filter by default if not specified
                                    tool_args['filters'] = {'patient_id': patient_id}
                                    tool_response_result = await getattr(self.db_tools, tool_name)(mock_db_session, mock_model_class, **tool_args)
                                else:
                                    tool_response_result = await getattr(self.db_tools, tool_name)(mock_db_session, mock_model_class, **tool_args)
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
                logger.error(f"PatientAgent LLM call failed or response processing error: {e}", exc_info=True)
                final_llm_response_text = "I'm sorry, I encountered an internal error while processing your request. Please try again or contact support."
                break
        
        if current_tool_round >= MAX_TOOL_CALL_ROUNDS:
            logger.warning(f"PatientAgent reached MAX_TOOL_CALL_ROUNDS ({MAX_TOOL_CALL_ROUNDS}). Terminating tool execution loop.")
            final_llm_response_text += "\n(Warning: Maximum tool call rounds reached. Further tool calls have been prevented.)"

        if not final_llm_response_text.strip():
             final_llm_response_text = "I couldn't generate a coherent response from the information provided. Please rephrase or provide more details."

        logger.info(f"PatientAgent generated final response: '{final_llm_response_text[:500]}...'")
        return final_llm_response_text


if __name__ == "__main__":
    # --- Test Setup for isolated testing of PatientAgent ---
    import os
    from app.core import logging as core_logging
    from app.rag.vector_store import initialize_vector_store, delete_collection, add_documents
    from app.rag.embeddings import initialize_genai_client
    from unittest.mock import AsyncMock, MagicMock, patch

    # Configure logging for the test run
    core_logging.setup_logging()

    print("\n--- PatientAgent Module Test Start ---")

    # Override settings for testing purposes
    class TestSettings(settings.__class__):
        GEMINI_API_KEY: str = os.environ.get("GEMINI_API_KEY", "YOUR_GEMINI_API_KEY_HERE")
        VECTOR_DB_URL: str = os.environ.get("VECTOR_DB_URL", "http://localhost:6333")
        VECTOR_DB_COLLECTION_NAME: str = "test_patient_agent_collection"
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
        print("\nWARNING: GEMINI_API_KEY is not set. PatientAgent LLM calls will fall back to mocked behavior ONLY.")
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

            # Add sample RAG documents specific to Patient Agent's domain
            await add_documents(
                texts=[
                    "Patient P001's primary care physician is Dr. Alice Green. Next appointment: 2023-12-15 for a general check-up.",
                    "Hospital visitor policy: 9 AM - 8 PM daily. Children under 12 must be accompanied by an adult.",
                    "Patient P002 has an allergy to penicillin. Emergency contact: Jane Doe (555-1234).",
                    "Billing inquiry FAQ: For questions about your bill, please contact the billing department at 555-5678 or visit our website.",
                    "Patient P003 is due for a flu shot. Reminder sent on 2023-11-20.",
                    "Post-surgery care instructions for knee arthroscopy: Keep wound dry, elevate leg, take prescribed pain medication, physiotherapy starts in 3 days."
                ],
                metadatas=[
                    {"patient_id": "P001", "type": "appointment", "source": "EHR", "doc_type": "summary"},
                    {"type": "policy", "source": "Hospital Admin", "doc_type": "visitor_policy"},
                    {"patient_id": "P002", "type": "medical_record", "source": "EHR", "doc_type": "allergy_emergency"},
                    {"type": "policy", "source": "Billing Dept", "doc_type": "billing_faq"},
                    {"patient_id": "P003", "type": "medical_record", "source": "EHR", "doc_type": "vaccination_reminder"},
                    {"patient_id": "P004", "type": "education", "source": "Surgery Dept", "doc_type": "post_op_care"}
                ],
                collection_name=settings.VECTOR_DB_COLLECTION_NAME
            )
            print("Sample documents added to RAG for PatientAgent.")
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
        
        # Scenario 1: Update phone number (triggers update_record tool)
        if "update my phone number to 555-9876" in last_user_message.lower() and "p001" in last_user_message.lower():
            return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(function_call=MagicMock(name="update_record", args={
                        "model": "PatientProfile", 
                        "item_id": "P001", 
                        "data": {"phone_number": "555-9876"}
                    }))
                ]))
            ])
        # Scenario 1b: After update_record tool call
        elif "phone_number: 555-9876" in function_responses_text.lower():
            return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(text="Your phone number for Patient P001 has been successfully updated to 555-9876. (Mocked LLM Confirmation)")
                ]))
            ])
        
        # Scenario 2: Schedule appointment (triggers create_record tool)
        elif "schedule a check-up appointment for next month" in last_user_message.lower() and "p001" in last_user_message.lower():
            return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(function_call=MagicMock(name="create_record", args={
                        "model": "Appointment", 
                        "data": {"patient_id": "P001", "type": "General Check-up", "date": "2023-12-15", "status": "scheduled"}
                    }))
                ]))
            ])
        # Scenario 2b: After create_record tool call
        elif "appointment_id: ap002" in function_responses_text.lower():
            return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(text="Your general check-up appointment for Patient P001 has been scheduled for December 15, 2023. A confirmation will be sent shortly. (Mocked LLM Confirmation)")
                ]))
            ])

        # Scenario 3: Get patient's medical history (triggers get_all tool for P002)
        elif "medical history for patient p002" in last_user_message.lower():
            return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(function_call=MagicMock(name="get_all", args={"model": "MedicalRecord", "filters": {"patient_id": "P002"}, "limit": 3}))
                ]))
            ])
        # Scenario 3b: After get_all tool call for P002
        elif "allergy to penicillin" in function_responses_text.lower() and "emergency contact" in function_responses_text.lower():
            return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(text="Patient P002's medical history shows an allergy to penicillin. Their emergency contact is Jane Doe at 555-1234. (Mocked LLM Result Summary)")
                ]))
            ])

        # Scenario 4: Web search for general health info
        elif "what are common symptoms of seasonal allergies" in last_user_message.lower():
            return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(function_call=MagicMock(name="search_web", args={"query": "common symptoms of seasonal allergies"}))
                ]))
            ])
        # Scenario 4b: After web search tool call
        elif "runny nose" in function_responses_text.lower() and "itchy eyes" in function_responses_text.lower():
            return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(text="Common symptoms of seasonal allergies include sneezing, runny nose, itchy eyes, and nasal congestion. (Mocked LLM summarizing web search)")
                ]))
            ])

        # Scenario 5: Generate a billing statement (triggers PDF tool)
        elif "generate a billing statement for p001" in last_user_message.lower():
            return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(function_call=MagicMock(name="generate_pdf_report", args={
                        "sections": [
                            {"type": "heading", "level": 1, "text": "Billing Statement - Patient P001"},
                            {"type": "paragraph", "text": "Statement for services rendered in November 2023."},
                            {"type": "list_item", "text": "Service Date: 2023-11-10, Type: Consultation, Amount: $150"},
                            {"type": "list_item", "text": "Service Date: 2023-11-15, Type: Lab Test, Amount: $75"},
                            {"type": "paragraph", "text": "Total Due: $225. Payment due by 2023-12-31."}
                        ],
                        "title": "Patient P001 Billing Statement"
                    }))
                ]))
            ])
        
        # Scenario 6: General inquiry that might use RAG directly (e.g., visitor policy)
        elif "what are the hospital's visitor hours" in last_user_message.lower():
            return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(text="Hospital visitor policy states that visitors are welcome between 9 AM and 8 PM daily. Children under 12 must be accompanied by an adult. (Mocked LLM Info from RAG)")
                ]))
            ])


        # Default fallback
        logger.warning(f"Mock LLM: No specific response found for: '{last_user_message[:100]}...'. Function responses: '{function_responses_text[:100]}...'. Returning fallback.")
        return MockGenerativeModelResponse(candidates=[
            MockCandidate(content=MockContent(parts=[
                MockPart(text="I'm not sure how to respond to that patient-related request. Please provide more details or ask a different question. (Mocked LLM Fallback)")
            ]))
        ])


    async def main_test_patient_agent():
        await setup_test_environment()

        # Mock the LLM's generate_content_async method for predictable responses
        with patch('google.generativeai.GenerativeModel.generate_content_async', new_callable=AsyncMock) as mock_llm_call:
            mock_llm_call.side_effect = mock_generate_content_async

            # Mock tools that are called by the agent
            WebSearchTools.search_web = AsyncMock(return_value=[
                {"title": "Seasonal Allergies: Symptoms and Treatment - Mayo Clinic", "link": "https://www.mayoclinic.org/seasonal-allergies", "snippet": "Common symptoms include sneezing, runny nose, watery eyes, and itchy throat."},
                {"title": "Understanding Allergic Rhinitis - AAAAI", "link": "https://www.aaaai.org/rhinitis", "snippet": "Allergic rhinitis, or hay fever, can cause nasal congestion, post-nasal drip, and fatigue."}
            ])

            PdfTools.generate_pdf_report = MagicMock(return_value=b"%PDF-BILLING-STATEMENT-P001%") 
            
            # DatabaseTools mock classes
            class MockPatientProfile:
                def __init__(self, id, name, phone_number="N/A", address="N/A"):
                    self.id = id
                    self.name = name
                    self.phone_number = phone_number
                    self.address = address
                def model_dump(self):
                    return {"id": self.id, "name": self.name, "phone_number": self.phone_number, "address": self.address}

            class MockAppointment:
                def __init__(self, id, patient_id, type, date, status):
                    self.id = id
                    self.patient_id = patient_id
                    self.type = type
                    self.date = date
                    self.status = status
                def model_dump(self):
                    return {"id": self.id, "patient_id": self.patient_id, "type": self.type, "date": self.date, "status": self.status}

            class MockMedicalRecord:
                def __init__(self, id, patient_id, type, content):
                    self.id = id
                    self.patient_id = patient_id
                    self.type = type
                    self.content = content
                def model_dump(self):
                    return {"id": self.id, "patient_id": self.patient_id, "type": self.type, "content": self.content}


            # Mock DatabaseTools methods
            mock_patient_profiles = {
                "P001": MockPatientProfile(id="P001", name="Alice Smith", phone_number="555-1111"),
                "P002": MockPatientProfile(id="P002", name="Bob Johnson", phone_number="555-2222")
            }
            
            mock_appointments = [
                MockAppointment(id="AP001", patient_id="P001", type="Annual Check-up", date="2023-12-15", status="scheduled")
            ]
            
            mock_medical_records = [
                MockMedicalRecord(id="MR001", patient_id="P002", type="Allergy", content="Penicillin"),
                MockMedicalRecord(id="MR002", patient_id="P002", type="Emergency Contact", content="Jane Doe (555-1234)")
            ]


            DatabaseTools.get_one_by_id = AsyncMock(side_effect=lambda db, model, item_id, **kwargs:
                mock_patient_profiles.get(item_id)
            )
            DatabaseTools.update_record = AsyncMock(side_effect=lambda db, model, item_id, data, **kwargs:
                (mock_patient_profiles[item_id].__setattr__("phone_number", data['phone_number']), mock_patient_profiles[item_id])[1] if item_id == "P001" and 'phone_number' in data else None
            )
            DatabaseTools.get_all = AsyncMock(side_effect=lambda db, model, filters=None, **kwargs:
                mock_medical_records if filters and filters.get("patient_id") == "P002" else mock_appointments if filters and filters.get("patient_id") == "P001" and model == "Appointment" else []
            )
            DatabaseTools.create_record = AsyncMock(side_effect=lambda db, model, data, **kwargs:
                MockAppointment(id="AP002", **data) if model == "Appointment" else None
            )

            rag_retriever = RAGRetriever()
            patient_agent = PatientAgent(rag_retriever=rag_retriever)

            # Mock AsyncSession for handle method context
            mock_db_session_for_context = AsyncMock()


            # --- Test Cases ---

            print("\n--- Running PatientAgent Test Cases ---")

            # Test 1: Update patient's phone number (should trigger update_record tool)
            query_1 = "I am Patient P001. Please update my phone number to 555-9876."
            context_1 = {"user_id": "P001", "patient_id": "P001", "chat_history": [], "db_session": mock_db_session_for_context}
            response_1 = await patient_agent.handle(query_1, context_1)
            print(f"Query: '{query_1}'\nResponse: {response_1}\n")
            assert "phone number for Patient P001 has been successfully updated" in response_1
            DatabaseTools.update_record.assert_called_once()
            assert DatabaseTools.update_record.call_args[1]['item_id'] == "P001"
            assert DatabaseTools.update_record.call_args[1]['data']['phone_number'] == "555-9876"
            assert mock_llm_call.call_count == 2 # Initial call + call after tool execution feedback
            mock_llm_call.reset_mock()
            DatabaseTools.update_record.reset_mock()


            # Test 2: Schedule a new appointment (should trigger create_record tool)
            query_2 = "I am Patient P001. I want to schedule a general check-up appointment for next month, around December 15th."
            context_2 = {"user_id": "P001", "patient_id": "P001", "chat_history": [], "db_session": mock_db_session_for_context}
            response_2 = await patient_agent.handle(query_2, context_2)
            print(f"Query: '{query_2}'\nResponse: {response_2}\n")
            assert "appointment for Patient P001 has been scheduled for December 15, 2023" in response_2
            DatabaseTools.create_record.assert_called_once()
            assert DatabaseTools.create_record.call_args[1]['data']['patient_id'] == "P001"
            assert DatabaseTools.create_record.call_args[1]['data']['type'] == "General Check-up"
            assert mock_llm_call.call_count == 2
            mock_llm_call.reset_mock()
            DatabaseTools.create_record.reset_mock()


            # Test 3: Retrieve patient medical history (should trigger get_all tool)
            query_3 = "I am Patient P002. Can you tell me about my medical history and emergency contact?"
            context_3 = {"user_id": "P002", "patient_id": "P002", "chat_history": [], "db_session": mock_db_session_for_context}
            response_3 = await patient_agent.handle(query_3, context_3)
            print(f"Query: '{query_3}'\nResponse: {response_3}\n")
            assert "medical history shows an allergy to penicillin" in response_3
            assert "emergency contact is Jane Doe at 555-1234" in response_3
            DatabaseTools.get_all.assert_called_once()
            assert DatabaseTools.get_all.call_args[1]['filters']['patient_id'] == "P002"
            assert mock_llm_call.call_count == 2
            mock_llm_call.reset_mock()
            DatabaseTools.get_all.reset_mock()


            # Test 4: General health information (should trigger search_web tool)
            query_4 = "What are common symptoms of seasonal allergies?"
            context_4 = {"user_id": "P003", "patient_id": "P003", "chat_history": [], "db_session": mock_db_session_for_context}
            response_4 = await patient_agent.handle(query_4, context_4)
            print(f"Query: '{query_4}'\nResponse: {response_4}\n")
            assert "Common symptoms of seasonal allergies include sneezing, runny nose, itchy eyes" in response_4
            WebSearchTools.search_web.assert_called_once_with(query="common symptoms of seasonal allergies")
            assert mock_llm_call.call_count == 2
            mock_llm_call.reset_mock()
            WebSearchTools.search_web.reset_mock()


            # Test 5: Generate a billing statement (should trigger generate_pdf_report tool)
            query_5 = "I am Patient P001. Can you generate a PDF of my billing statement for November 2023?"
            context_5 = {"user_id": "P001", "patient_id": "P001", "chat_history": [], "db_session": mock_db_session_for_context}
            response_5 = await patient_agent.handle(query_5, context_5)
            print(f"Query: '{query_5}'\nResponse: {response_5}\n")
            assert "successfully generated PDF report" in response_5.lower()
            PdfTools.generate_pdf_report.assert_called_once()
            assert mock_llm_call.call_count == 2
            mock_llm_call.reset_mock()
            PdfTools.generate_pdf_report.reset_mock()
            
            # Test 6: Empty message (should lead to fallback)
            query_6 = ""
            context_6 = {"user_id": "P001", "patient_id": "P001", "db_session": mock_db_session_for_context}
            response_6 = await patient_agent.handle(query_6, context_6)
            print(f"Query: '{query_6}'\nResponse: {response_6}\n")
            assert "not sure how to respond" in response_6.lower() or "couldn't generate a coherent response" in response_6.lower()
            assert mock_llm_call.call_count == 1 
            mock_llm_call.reset_mock()

            # Test 7: Message without patient_id (should return specific error)
            query_7 = "Update my address to 123 Main St."
            context_7 = {"user_id": "test_user", "chat_history": [], "db_session": mock_db_session_for_context}
            response_7 = await patient_agent.handle(query_7, context_7)
            print(f"Query: '{query_7}' (No patient_id)\nResponse: {response_7}\n")
            assert "I need your patient ID to access your personal records" in response_7
            assert mock_llm_call.call_count == 0 # LLM should not be called in this case
            mock_llm_call.reset_mock()


        print("\n--- PatientAgent Module Test End ---")
        
        # Cleanup RAG collection
        try:
            await delete_collection(settings.VECTOR_DB_COLLECTION_NAME)
            print(f"Cleaned up Qdrant collection: {settings.VECTOR_DB_COLLECTION_NAME}")
        except Exception as e:
            print(f"Error during Qdrant cleanup: {e}")

    asyncio.run(main_test_patient_agent())
