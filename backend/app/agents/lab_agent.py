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

# System prompt specific to the Lab Agent
LAB_SYSTEM_PROMPT_ADDENDUM = """
You are a highly efficient and accurate Lab Agent in a hospital multi-agent system. Your primary responsibilities include:
- Processing requests for lab tests (e.g., blood work, urine analysis, imaging).
- Retrieving and providing lab test results for patients.
- Explaining lab values and their clinical significance in an understandable manner.
- Consulting hospital lab protocols and patient records (via RAG and database tools).
- Generating official lab reports or summaries (via PDF tools) when required.
- Ensuring compliance with laboratory safety and quality control standards.
- ALWAYS prioritize accuracy, timely delivery of results, and clear communication.
- If a test interpretation is complex or ambiguous, suggest referring to a Doctor Agent or a human pathologist.

When responding, be precise and data-driven. If ordering tests, confirm the patient context.
If you decide to use a tool, make sure to call it with the correct parameters. After a tool call,
you MUST process the tool's output and provide a natural language summary or continuation of the task.
"""

class LabAgent(BaseAgent):
    """
    The LabAgent is a specialized LLM-backed agent responsible for managing lab test
    requests, retrieving results, interpreting lab values, and interacting with
    the hospital's laboratory information system. It leverages RAG for internal
    lab protocols, a database for patient lab records, and external web search
    for broader test interpretations.
    """

    def __init__(self, rag_retriever: RAGRetriever):
        """
        Initializes the LabAgent.

        Args:
            rag_retriever: An instance of `RAGRetriever` to fetch relevant
                           contextual documents (e.g., lab protocols, normal ranges,
                           patient's past lab results).
        """
        super().__init__(
            name="LabAgent",
            description="Processes lab test requests, retrieves results, and explains lab values.",
            system_prompt_override=LAB_SYSTEM_PROMPT_ADDENDUM
        )
        self.set_rag_retriever(rag_retriever)
        logger.info("LabAgent initialized and RAGRetriever set.")

    async def handle(self, message: str, context: Dict[str, Any]) -> str:
        """
        Handles incoming messages related to lab tests, including ordering new tests,
        retrieving existing results, interpreting values, or general lab inquiries.

        The agent analyzes the message, retrieves relevant information from RAG/DB,
        uses external search if needed, interacts with the LLM to process the information,
        and generates a coherent response or initiates a tool action.

        Args:
            message: The incoming message or query (e.g., "Order a CBC for P001",
                     "What are the results of P002's last blood sugar test?",
                     "Explain elevated creatinine levels").
            context: A dictionary containing contextual information, which may include:
                     - 'user_id': The ID of the user sending the message.
                     - 'patient_id': The ID of the patient if the message is patient-specific.
                     - 'chat_history': A list of previous messages in the conversation (role: content).
                     - 'db_session': An optional SQLAlchemy AsyncSession for direct database operations.
                                     (Note: For isolated testing in `if __name__ == "__main__"`,
                                     this is mocked. In a live FastAPI app, it would be passed.)
                     - Any other relevant data for the lab context.

        Returns:
            A string response from the LabAgent, which could be a confirmation of an order,
            lab results, an interpretation of values, or a request for more information.

        Raises:
            ValueError: If the LLM interaction fails or an essential tool operation
                        does not return expected results.
            Exception: For other unexpected errors during processing.
        """
        logger.info(f"LabAgent received message: '{message}' for patient_id: {context.get('patient_id', 'N/A')}")

        patient_id = context.get("patient_id")
        chat_history = context.get("chat_history", [])
        db_session = context.get("db_session") # Use provided session or mock for tests

        # Step 1: Initial RAG retrieval to gather relevant lab protocols, patient's past results, etc.
        rag_context_str = ""
        if self.rag_retriever:
            try:
                rag_query_text = f"Lab protocols, test definitions, normal ranges, or patient lab history relevant to: {message}"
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
                    logger.debug(f"LabAgent RAG retrieved {len(retrieved_docs)} documents.")
                else:
                    logger.debug("LabAgent RAG found no highly relevant documents.")
            except Exception as e:
                logger.warning(f"LabAgent failed to retrieve RAG context, proceeding without it: {e}")
                rag_context_str = "Failed to retrieve RAG context due to an error."
        else:
            logger.warning("LabAgent RAGRetriever not configured.")

        # Format chat history for the LLM
        formatted_chat_history = []
        for chat_item in chat_history:
            formatted_chat_history.append({"role": chat_item['role'], "parts": [chat_item['content']]})

        # Add the current message to the prompt
        current_prompt_message = {
            "role": "user",
            "parts": [
                f"Current Patient ID: {patient_id if patient_id else 'Not specified'}\n"
                f"Lab Context (Hospital Policies, Patient History, Normal Ranges):\n{rag_context_str}\n\n"
                f"Incoming Request: {message}\n\n"
                "Please analyze the request, use the available tools if necessary to order tests, "
                "retrieve results, or get external information. Then, provide a detailed, accurate, and professional response. "
                "If you need to make a tool call, ensure the tool name and arguments are correct. "
                "If you have enough information, provide the lab-related information or confirm the action directly."
            ]
        }
        
        # Combine chat history and current message for the LLM conversation
        messages_for_llm: List[Dict[str, Any]] = formatted_chat_history + [current_prompt_message]

        # Define the tools available to the LLM (functions, not instances)
        available_tools = [
            self.db_tools.get_all, # To retrieve lab results
            self.db_tools.create_record, # To order new lab tests (conceptual: creating a LabOrder record)
            self.web_search_tools.search_web, # For general knowledge about lab tests or complex interpretations
            self.pdf_tools.generate_pdf_report, # To generate a lab report summary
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
                    final_llm_response_text = "I couldn't generate a coherent response from the lab information. Please rephrase or provide more details."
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

                        logger.info(f"LabAgent LLM requested tool call: {tool_name} with args: {tool_args}")
                        
                        tool_response_result: Any = None
                        tool_execution_error: Optional[str] = None
                        try:
                            # Dynamically call the tool based on the LLM's decision
                            # NOTE: DatabaseTools methods require an AsyncSession and a model class.
                            # For isolated testing, we use `MagicMock()` for `db_session` and a dummy model.
                            # In a live FastAPI app, `db_session` from context should be used.
                            mock_db_session = db_session if db_session else MagicMock()
                            mock_model_class = MagicMock() # Placeholder for a real SQLAlchemy model

                            if hasattr(self.web_search_tools, tool_name):
                                tool_response_result = await getattr(self.web_search_tools, tool_name)(**tool_args)
                            elif hasattr(self.pdf_tools, tool_name):
                                tool_response_result = self.pdf_tools.generate_pdf_report(**tool_args)
                            elif hasattr(self.db_tools, tool_name):
                                # Special handling for database tools to pass db_session and model
                                # The LLM prompt must be clear about required 'model' parameter
                                if 'model' in tool_args:
                                    # In a real system, 'model' would map to an actual SQLAlchemy ORM class.
                                    # For testing, we just pass the mock.
                                    model_name_for_tool = tool_args.pop('model')
                                    # For simplicity, we are using a general `MagicMock()` for `model` here.
                                    # In a real scenario, you would have a lookup `model_mapping[model_name_for_tool]`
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
                logger.error(f"LabAgent LLM call failed or response processing error: {e}", exc_info=True)
                final_llm_response_text = "I'm sorry, I encountered an internal error while processing your request. Please try again or contact support."
                break
        
        if current_tool_round >= MAX_TOOL_CALL_ROUNDS:
            logger.warning(f"LabAgent reached MAX_TOOL_CALL_ROUNDS ({MAX_TOOL_CALL_ROUNDS}). Terminating tool execution loop.")
            final_llm_response_text += "\n(Warning: Maximum tool call rounds reached. Further tool calls have been prevented.)"

        if not final_llm_response_text.strip():
             final_llm_response_text = "I couldn't generate a coherent response from the lab information. Please rephrase or provide more details."

        logger.info(f"LabAgent generated final response: '{final_llm_response_text[:500]}...'")
        return final_llm_response_text


if __name__ == "__main__":
    # --- Test Setup for isolated testing of LabAgent ---
    import os
    from app.core import logging as core_logging
    from app.rag.vector_store import initialize_vector_store, delete_collection, add_documents
    from app.rag.embeddings import initialize_genai_client
    from unittest.mock import AsyncMock, MagicMock, patch

    # Configure logging for the test run
    core_logging.setup_logging()

    print("\n--- LabAgent Module Test Start ---")

    # Override settings for testing purposes
    class TestSettings(settings.__class__):
        GEMINI_API_KEY: str = os.environ.get("GEMINI_API_KEY", "YOUR_GEMINI_API_KEY_HERE")
        VECTOR_DB_URL: str = os.environ.get("VECTOR_DB_URL", "http://localhost:6333")
        VECTOR_DB_COLLECTION_NAME: str = "test_lab_agent_collection"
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
        print("\nWARNING: GEMINI_API_KEY is not set. LabAgent LLM calls will fall back to mocked behavior ONLY.")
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

            # Add sample RAG documents specific to Lab Agent's domain
            await add_documents(
                texts=[
                    "Lab protocol for CBC test: Requires EDTA tube, 2ml blood sample. Results typically available in 2 hours.",
                    "Normal range for Fasting Blood Glucose: 70-99 mg/dL. Values above 126 mg/dL on two separate tests indicate diabetes.",
                    "Patient P001 had a CBC on 2023-11-01: WBC 7.5 (Normal), RBC 4.8 (Normal), Platelets 250 (Normal).",
                    "Patient P002's Fasting Blood Glucose on 2023-10-25 was 135 mg/dL. Repeat test recommended.",
                    "Hospital policy on critical lab values: Report immediately to attending physician.",
                    "Urine analysis results interpretation: Elevated leukocyte esterase suggests UTI. Presence of ketones may indicate uncontrolled diabetes or starvation.",
                    "How to prepare for a lipid panel: Fast for 9-12 hours prior to the blood draw, no alcohol for 24 hours."
                ],
                metadatas=[
                    {"type": "protocol", "test_name": "CBC", "source": "Lab Handbook", "doc_type": "procedure"},
                    {"type": "normal_range", "test_name": "FBG", "source": "Lab Handbook", "doc_type": "reference"},
                    {"patient_id": "P001", "type": "lab_result", "test_name": "CBC", "source": "LIMS", "doc_date": "2023-11-01"},
                    {"patient_id": "P002", "type": "lab_result", "test_name": "FBG", "source": "LIMS", "doc_date": "2023-10-25"},
                    {"type": "policy", "source": "Hospital Admin", "doc_type": "critical_value_policy"},
                    {"type": "normal_range", "test_name": "Urine Analysis", "source": "Lab Handbook", "doc_type": "interpretation"},
                    {"type": "protocol", "test_name": "Lipid Panel", "source": "Lab Handbook", "doc_type": "preparation"},
                ],
                collection_name=settings.VECTOR_DB_COLLECTION_NAME
            )
            print("Sample documents added to RAG for LabAgent.")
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
        
        # Scenario 1: Order a test (triggers create_record tool)
        if "order a cbc for p003" in last_user_message.lower():
            return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(function_call=MagicMock(name="create_record", args={
                        "model": "LabOrder", 
                        "data": {"patient_id": "P003", "test_type": "CBC", "status": "ordered", "priority": "routine"}
                    }))
                ]))
            ])
        # Scenario 1b: After create_record tool call
        elif "status: ordered" in function_responses_text.lower() and "p003" in function_responses_text.lower():
            return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(text="A Complete Blood Count (CBC) has been successfully ordered for Patient P003. The order ID is LO001. Please instruct the patient to proceed to the lab for sample collection. (Mocked LLM Confirmation)")
                ]))
            ])
        
        # Scenario 2: Get lab results (triggers get_all tool for P001)
        elif "results for p001" in last_user_message.lower() and "cbc" in last_user_message.lower():
            return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(function_call=MagicMock(name="get_all", args={"model": "LabResult", "filters": {"patient_id": "P001", "test_name": "CBC"}, "limit": 1}))
                ]))
            ])
        # Scenario 2b: After get_all tool call for P001's CBC
        elif "patient_id: p001" in function_responses_text.lower() and "wbc 7.5" in function_responses_text.lower():
            return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(text="For Patient P001, the CBC results from 2023-11-01 show White Blood Cells (WBC) 7.5, Red Blood Cells (RBC) 4.8, and Platelets 250. All values are within normal ranges. (Mocked LLM Result Summary)")
                ]))
            ])

        # Scenario 3: Interpret high blood sugar (direct text response, assuming RAG context helps)
        elif "high blood sugar levels" in last_user_message.lower() or "glucose 135" in function_responses_text.lower():
             return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(text="A fasting blood glucose of 135 mg/dL is elevated and falls into the diabetic range. This typically indicates Type 2 Diabetes Mellitus if consistent across multiple tests. It is crucial to consult a doctor for a full diagnosis and treatment plan. (Mocked LLM Interpretation)")
                ]))
            ])
        
        # Scenario 4: Web search for obscure test interpretation
        elif "interpret procalcitonin levels" in last_user_message.lower():
            return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(function_call=MagicMock(name="search_web", args={"query": "procalcitonin levels interpretation and significance"}))
                ]))
            ])
        # Scenario 4b: After web search tool call
        elif "procalcitonin" in function_responses_text.lower() and "bacterial infection" in function_responses_text.lower():
            return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(text="Procalcitonin (PCT) levels are primarily used as a biomarker for bacterial infections, especially sepsis. Elevated levels suggest a bacterial infection is likely, while low levels make it less likely. Your doctor will use this result in conjunction with other clinical findings. (Mocked LLM summarizing web search)")
                ]))
            ])

        # Scenario 5: Generate a lab report summary (triggers PDF tool)
        elif "generate a lab report summary for p002's fbg" in last_user_message.lower():
            return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(function_call=MagicMock(name="generate_pdf_report", args={
                        "sections": [
                            {"type": "heading", "level": 1, "text": "Lab Report Summary - Patient P002"},
                            {"type": "paragraph", "text": "Report for Fasting Blood Glucose (FBG) test performed on 2023-10-25."},
                            {"type": "list_item", "text": "Test: Fasting Blood Glucose (FBG)"},
                            {"type": "list_item", "text": "Result: 135 mg/dL"},
                            {"type": "list_item", "text": "Normal Range: 70-99 mg/dL"},
                            {"type": "paragraph", "text": "Interpretation: Elevated, indicative of potential diabetes. Recommend follow-up with Doctor Agent."}
                        ],
                        "title": "Patient P002 FBG Lab Summary"
                    }))
                ]))
            ])


        # Default fallback
        logger.warning(f"Mock LLM: No specific response found for: '{last_user_message[:100]}...'. Function responses: '{function_responses_text[:100]}...'. Returning fallback.")
        return MockGenerativeModelResponse(candidates=[
            MockCandidate(content=MockContent(parts=[
                MockPart(text="I'm not sure how to respond to that lab-related request, please provide more details or ask a different question. (Mocked LLM Fallback)")
            ]))
        ])


    async def main_test_lab_agent():
        await setup_test_environment()

        # Mock the LLM's generate_content_async method for predictable responses
        with patch('google.generativeai.GenerativeModel.generate_content_async', new_callable=AsyncMock) as mock_llm_call:
            mock_llm_call.side_effect = mock_generate_content_async

            # Mock tools that are called by the agent (these are static methods, so can be directly assigned)
            
            # WebSearchTools mock
            WebSearchTools.search_web = AsyncMock(return_value=[
                {"title": "Procalcitonin levels - MedlinePlus", "link": "https://medlineplus.gov/procalcitonin.html", "snippet": "Procalcitonin (PCT) is a biomarker that can help diagnose severe bacterial infections and sepsis."},
                {"title": "Role of Procalcitonin in Sepsis - NCBI", "link": "https://www.ncbi.nlm.nih.gov/articles/PMCXXXXX/", "snippet": "Elevated PCT levels correlate with the severity of bacterial infection and can guide antibiotic therapy."}
            ])

            # PdfTools mock
            PdfTools.generate_pdf_report = MagicMock(return_value=b"%PDF-LAB-REPORT-P002-FBG%") 
            
            # DatabaseTools mock (need basic models for it to reference)
            class MockLabOrder:
                # Minimal attributes to satisfy potential lookups by LLM
                def __init__(self, patient_id, test_type, status, priority):
                    self.id = "LO001" # Mock a generated ID
                    self.patient_id = patient_id
                    self.test_type = test_type
                    self.status = status
                    self.priority = priority
                def model_dump(self):
                    return {"id": self.id, "patient_id": self.patient_id, "test_type": self.test_type, "status": self.status, "priority": self.priority}

            class MockLabResult:
                # Minimal attributes for returning lab results
                def __init__(self, patient_id, test_name, result_value, units, doc_date):
                    self.id = "LR001" # Mock an ID
                    self.patient_id = patient_id
                    self.test_name = test_name
                    self.result_value = result_value
                    self.units = units
                    self.doc_date = doc_date
                def model_dump(self):
                    return {"id": self.id, "patient_id": self.patient_id, "test_name": self.test_name, "result_value": self.result_value, "units": self.units, "doc_date": self.doc_date}


            # Mock DatabaseTools methods
            DatabaseTools.create_record = AsyncMock(side_effect=lambda db, model, data: # `db`, `model` are ignored here
                MockLabOrder(**data)
            )
            DatabaseTools.get_all = AsyncMock(side_effect=lambda db, model, filters, **kwargs:
                [MockLabResult(patient_id="P001", test_name="CBC", result_value="WBC 7.5, RBC 4.8, Platelets 250", units="N/A", doc_date="2023-11-01")] if filters.get("patient_id") == "P001" and filters.get("test_name") == "CBC" else []
            )

            rag_retriever = RAGRetriever()
            lab_agent = LabAgent(rag_retriever=rag_retriever)

            # Mock AsyncSession for handle method context (though `db_session` is mocked internally by tool mocks)
            mock_db_session_for_context = AsyncMock()


            # --- Test Cases ---

            print("\n--- Running LabAgent Test Cases ---")

            # Test 1: Order a new lab test (should trigger create_record tool)
            query_1 = "Please order a CBC for patient P003, routine priority."
            context_1 = {"user_id": "test_doctor", "patient_id": "P003", "chat_history": [], "db_session": mock_db_session_for_context}
            response_1 = await lab_agent.handle(query_1, context_1)
            print(f"Query: '{query_1}'\nResponse: {response_1}\n")
            assert "A Complete Blood Count (CBC) has been successfully ordered for Patient P003" in response_1
            DatabaseTools.create_record.assert_called_once()
            assert DatabaseTools.create_record.call_args[1]['data']['patient_id'] == "P003"
            assert mock_llm_call.call_count == 2 # Initial call + call after tool execution feedback
            mock_llm_call.reset_mock()
            DatabaseTools.create_record.reset_mock()


            # Test 2: Retrieve lab results for a patient (should trigger get_all tool)
            query_2 = "Can I get the CBC results for patient P001?"
            context_2 = {"user_id": "test_nurse", "patient_id": "P001", "chat_history": [], "db_session": mock_db_session_for_context}
            response_2 = await lab_agent.handle(query_2, context_2)
            print(f"Query: '{query_2}'\nResponse: {response_2}\n")
            assert "For Patient P001, the CBC results from 2023-11-01 show" in response_2
            DatabaseTools.get_all.assert_called_once()
            assert DatabaseTools.get_all.call_args[1]['filters']['patient_id'] == "P001"
            assert mock_llm_call.call_count == 2
            mock_llm_call.reset_mock()
            DatabaseTools.get_all.reset_mock()


            # Test 3: Interpret elevated blood sugar (direct LLM response, uses RAG context)
            query_3 = "What does a fasting blood glucose of 135 mg/dL mean for patient P002?"
            context_3 = {"user_id": "test_doctor", "patient_id": "P002", "chat_history": [], "db_session": mock_db_session_for_context}
            response_3 = await lab_agent.handle(query_3, context_3)
            print(f"Query: '{query_3}'\nResponse: {response_3}\n")
            assert "elevated and falls into the diabetic range" in response_3
            assert mock_llm_call.call_count == 1
            mock_llm_call.reset_mock()


            # Test 4: External search for complex interpretation (should trigger search_web tool)
            query_4 = "How do I interpret procalcitonin levels in the context of sepsis?"
            context_4 = {"user_id": "test_resident", "chat_history": [], "db_session": mock_db_session_for_context}
            response_4 = await lab_agent.handle(query_4, context_4)
            print(f"Query: '{query_4}'\nResponse: {response_4}\n")
            assert "Procalcitonin (PCT) levels are primarily used as a biomarker for bacterial infections" in response_4
            WebSearchTools.search_web.assert_called_once_with(query="procalcitonin levels interpretation and significance")
            assert mock_llm_call.call_count == 2
            mock_llm_call.reset_mock()
            WebSearchTools.search_web.reset_mock()


            # Test 5: Generate a lab report summary (should trigger generate_pdf_report tool)
            query_5 = "Generate a PDF summary of patient P002's fasting blood glucose results."
            context_5 = {"user_id": "test_doctor", "patient_id": "P002", "chat_history": [], "db_session": mock_db_session_for_context}
            response_5 = await lab_agent.handle(query_5, context_5)
            print(f"Query: '{query_5}'\nResponse: {response_5}\n")
            assert "successfully generated PDF report" in response_5.lower()
            PdfTools.generate_pdf_report.assert_called_once()
            assert mock_llm_call.call_count == 2
            mock_llm_call.reset_mock()
            PdfTools.generate_pdf_report.reset_mock()
            
            # Test 6: Empty message (should lead to fallback)
            query_6 = ""
            context_6 = {"user_id": "test_user", "db_session": mock_db_session_for_context}
            response_6 = await lab_agent.handle(query_6, context_6)
            print(f"Query: '{query_6}'\nResponse: {response_6}\n")
            assert "not sure how to respond" in response_6.lower() or "couldn't generate a coherent response" in response_6.lower()
            assert mock_llm_call.call_count == 1 
            mock_llm_call.reset_mock()

        print("\n--- LabAgent Module Test End ---")
        
        # Cleanup RAG collection
        try:
            await delete_collection(settings.VECTOR_DB_COLLECTION_NAME)
            print(f"Cleaned up Qdrant collection: {settings.VECTOR_DB_COLLECTION_NAME}")
        except Exception as e:
            print(f"Error during Qdrant cleanup: {e}")

    asyncio.run(main_test_lab_agent())
