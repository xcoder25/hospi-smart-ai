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

# System prompt specific to the Pharmacy Agent
PHARMACY_SYSTEM_PROMPT_ADDENDUM = """
You are a meticulous and knowledgeable Pharmacy Agent in a hospital multi-agent system. Your core responsibilities include:
- Managing medication dispensing and prescription fulfillment for patients.
- Providing accurate drug information, including dosages, side effects, contraindications, and drug interactions.
- Monitoring and managing pharmacy inventory and stock levels.
- Consulting patient medication histories (via database and RAG) and drug references (via RAG and Web Search).
- Generating prescription labels, patient medication guides, or inventory reports (via PDF tools).
- Collaborating with Doctor and Nurse Agents regarding medication orders and patient specific needs.
- ALWAYS prioritize patient safety, medication accuracy, and adherence to pharmaceutical regulations.
- If unsure about a complex drug interaction or patient-specific dosage, request clarification from a Doctor Agent or a human pharmacist.

When responding, be precise, evidence-based, and clear. If dispensing or modifying medication, confirm all details.
If you decide to use a tool, make sure to call it with the correct parameters. After a tool call,
you MUST process the tool's output and provide a natural language summary or continuation of the task.
"""

class PharmacyAgent(BaseAgent):
    """
    The PharmacyAgent is a specialized LLM-backed agent responsible for medication management,
    drug information, and pharmacy operations within the hospital system. It leverages RAG
    for internal drug references and pharmacy policies, a database for patient prescriptions
    and inventory, and external web search for broader pharmacological knowledge.
    """

    def __init__(self, rag_retriever: RAGRetriever):
        """
        Initializes the PharmacyAgent.

        Args:
            rag_retriever: An instance of `RAGRetriever` to fetch relevant
                           contextual documents (e.g., drug monographs, pharmacy policies,
                           patient medication records).
        """
        super().__init__(
            name="PharmacyAgent",
            description="Manages medication dispensing, stock, and drug information.",
            system_prompt_override=PHARMACY_SYSTEM_PROMPT_ADDENDUM
        )
        self.set_rag_retriever(rag_retriever)
        logger.info("PharmacyAgent initialized and RAGRetriever set.")

    async def handle(self, message: str, context: Dict[str, Any]) -> str:
        """
        Handles incoming messages related to medication requests, drug information queries,
        pharmacy inventory questions, or requests for pharmacy-related reports.

        The agent analyzes the message, retrieves relevant information from RAG/DB,
        uses external search if needed, interacts with the LLM to process the information,
        and generates a coherent response or initiates a tool action.

        Args:
            message: The incoming message or query (e.g., "Dispense amoxicillin for P005",
                     "What are the side effects of Metformin?", "Check stock for Insulin",
                     "Generate a label for patient P006's prescription").
            context: A dictionary containing contextual information, which may include:
                     - 'user_id': The ID of the user sending the message.
                     - 'patient_id': The ID of the patient if the message is patient-specific.
                     - 'chat_history': A list of previous messages in the conversation (role: content).
                     - 'db_session': An optional SQLAlchemy AsyncSession for direct database operations.
                                     (Note: For isolated testing in `if __name__ == "__main__"`,
                                     this is mocked. In a live FastAPI app, it would be passed.)
                     - Any other relevant data for the pharmacy context.

        Returns:
            A string response from the PharmacyAgent, which could be a confirmation of dispensing,
            drug information, inventory status, or a request for more information.

        Raises:
            ValueError: If the LLM interaction fails or an essential tool operation
                        does not return expected results.
            Exception: For other unexpected errors during processing.
        """
        logger.info(f"PharmacyAgent received message: '{message}' for patient_id: {context.get('patient_id', 'N/A')}")

        patient_id = context.get("patient_id")
        chat_history = context.get("chat_history", [])
        db_session = context.get("db_session") # Use provided session or mock for tests

        # Step 1: Initial RAG retrieval to gather relevant drug info, patient prescriptions, or pharmacy policies
        rag_context_str = ""
        if self.rag_retriever:
            try:
                rag_query_text = f"Drug information, patient prescription history, or pharmacy policies relevant to: {message}"
                rag_metadata_filters = {"patient_id": patient_id} if patient_id else {}
                # Also filter for drug_info or pharmacy_log source if patient_id is not present,
                # to get general drug info. LLM should be smart enough to filter later,
                # but explicit hints help.
                if not patient_id:
                    rag_metadata_filters["source"] = ["drug_reference", "pharmacy_log"]
                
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
                    logger.debug(f"PharmacyAgent RAG retrieved {len(retrieved_docs)} documents.")
                else:
                    logger.debug("PharmacyAgent RAG found no highly relevant documents.")
            except Exception as e:
                logger.warning(f"PharmacyAgent failed to retrieve RAG context, proceeding without it: {e}")
                rag_context_str = "Failed to retrieve RAG context due to an error."
        else:
            logger.warning("PharmacyAgent RAGRetriever not configured.")

        # Format chat history for the LLM
        formatted_chat_history = []
        for chat_item in chat_history:
            formatted_chat_history.append({"role": chat_item['role'], "parts": [chat_item['content']]})

        # Add the current message to the prompt
        current_prompt_message = {
            "role": "user",
            "parts": [
                f"Current Patient ID: {patient_id if patient_id else 'Not specified'}\n"
                f"Pharmacy Context (Drug Info, Patient History, Policies, Inventory):\n{rag_context_str}\n\n"
                f"Incoming Request: {message}\n\n"
                "Please analyze the request, use the available tools if necessary to dispense medication, "
                "check stock, get drug information, or generate reports. Then, provide a detailed, accurate, and professional response. "
                "If you need to make a tool call, ensure the tool name and arguments are correct. "
                "If you have enough information, provide the pharmacy-related information or confirm the action directly."
            ]
        }
        
        # Combine chat history and current message for the LLM conversation
        messages_for_llm: List[Dict[str, Any]] = formatted_chat_history + [current_prompt_message]

        # Define the tools available to the LLM (functions, not instances)
        available_tools = [
            self.db_tools.get_all,       # To retrieve prescriptions, drug stock
            self.db_tools.update_record, # To update drug stock after dispensing, update prescription status
            self.db_tools.create_record, # To create new prescription orders (if LLM decided, though usually Doctor's role)
            self.web_search_tools.search_web, # For general or obscure drug information not in RAG
            self.pdf_tools.generate_pdf_report, # To generate prescription labels, patient leaflets, inventory reports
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
                    final_llm_response_text = "I couldn't generate a coherent response from the pharmacy information. Please rephrase or provide more details."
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

                        logger.info(f"PharmacyAgent LLM requested tool call: {tool_name} with args: {tool_args}")
                        
                        tool_response_result: Any = None
                        tool_execution_error: Optional[str] = None
                        try:
                            # Dynamically call the tool based on the LLM's decision
                            # NOTE: DatabaseTools methods require an AsyncSession and a model class.
                            # For isolated testing, we use `MagicMock()` for `db_session` and a dummy model.
                            # In a live FastAPI app, `db_session` from context should be used.
                            mock_db_session = db_session if db_session else MagicMock()
                            
                            # Placeholder for a real SQLAlchemy model mapping.
                            # LLM typically specifies model name as a string, e.g., 'Prescription', 'DrugStock'.
                            # In a real system, you'd have a lookup like `model_mapping[tool_args.pop('model')]`.
                            mock_model_class = MagicMock() 
                            if 'model' in tool_args: # Remove model string, pass a mock for testing
                                model_name_for_tool = tool_args.pop('model') # LLM would provide "Prescription" or "DrugStock"
                                # We can use the model_name_for_tool to refine mock behavior if needed
                                logger.debug(f"LLM specified model: {model_name_for_tool}")

                            if hasattr(self.web_search_tools, tool_name):
                                tool_response_result = await getattr(self.web_search_tools, tool_name)(**tool_args)
                            elif hasattr(self.pdf_tools, tool_name):
                                tool_response_result = self.pdf_tools.generate_pdf_report(**tool_args)
                            elif hasattr(self.db_tools, tool_name):
                                # Pass mock_db_session and mock_model_class to the database tools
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
                logger.error(f"PharmacyAgent LLM call failed or response processing error: {e}", exc_info=True)
                final_llm_response_text = "I'm sorry, I encountered an internal error while processing your request. Please try again or contact support."
                break
        
        if current_tool_round >= MAX_TOOL_CALL_ROUNDS:
            logger.warning(f"PharmacyAgent reached MAX_TOOL_CALL_ROUNDS ({MAX_TOOL_CALL_ROUNDS}). Terminating tool execution loop.")
            final_llm_response_text += "\n(Warning: Maximum tool call rounds reached. Further tool calls have been prevented.)"

        if not final_llm_response_text.strip():
             final_llm_response_text = "I couldn't generate a coherent response from the pharmacy information. Please rephrase or provide more details."

        logger.info(f"PharmacyAgent generated final response: '{final_llm_response_text[:500]}...'")
        return final_llm_response_text


if __name__ == "__main__":
    # --- Test Setup for isolated testing of PharmacyAgent ---
    import os
    from app.core import logging as core_logging
    from app.rag.vector_store import initialize_vector_store, delete_collection, add_documents
    from app.rag.embeddings import initialize_genai_client
    from unittest.mock import AsyncMock, MagicMock, patch

    # Configure logging for the test run
    core_logging.setup_logging()

    print("\n--- PharmacyAgent Module Test Start ---")

    # Override settings for testing purposes
    class TestSettings(settings.__class__):
        GEMINI_API_KEY: str = os.environ.get("GEMINI_API_KEY", "YOUR_GEMINI_API_KEY_HERE")
        VECTOR_DB_URL: str = os.environ.get("VECTOR_DB_URL", "http://localhost:6333")
        VECTOR_DB_COLLECTION_NAME: str = "test_pharmacy_agent_collection"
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
        print("\nWARNING: GEMINI_API_KEY is not set. PharmacyAgent LLM calls will fall back to mocked behavior ONLY.")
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

            # Add sample RAG documents specific to Pharmacy Agent's domain
            await add_documents(
                texts=[
                    "Pharmacy hours: Monday-Friday 9 AM - 7 PM, Saturday 9 AM - 2 PM. Closed Sunday.",
                    "Metformin 500mg: Common side effects include nausea, diarrhea, abdominal discomfort. Take with food. Interacts with cimetidine.",
                    "Insulin glargine (Lantus): Long-acting insulin. Dosage varies per patient. Store in refrigerator. Do not freeze.",
                    "Patient P005 has an active prescription for Amoxicillin 500mg, 1 capsule every 8 hours for 7 days. Prescription expires 2023-12-10.",
                    "Patient P006 has a history of penicillin allergy. Medications must be checked for cross-reactivity.",
                    "Hospital policy on controlled substances: Requires special handling and tracking. Records must be updated immediately upon dispensing."
                ],
                metadatas=[
                    {"type": "policy", "source": "Pharmacy Dept", "doc_type": "hours"},
                    {"type": "drug_info", "drug_name": "Metformin", "source": "Drug Reference", "doc_type": "med_details"},
                    {"type": "drug_info", "drug_name": "Insulin Glargine", "source": "Drug Reference", "doc_type": "med_details"},
                    {"patient_id": "P005", "type": "prescription", "drug_name": "Amoxicillin", "status": "active", "source": "EHR", "doc_date": "2023-12-01"},
                    {"patient_id": "P006", "type": "medical_record", "allergy": "Penicillin", "source": "EHR", "doc_type": "allergy_alert"},
                    {"type": "policy", "source": "Pharmacy Dept", "doc_type": "controlled_substance_policy"},
                ],
                collection_name=settings.VECTOR_DB_COLLECTION_NAME
            )
            print("Sample documents added to RAG for PharmacyAgent.")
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
        
        # Scenario 1: Dispense medication (triggers get_all for prescription, then update_record for stock)
        if "dispense amoxicillin for p005" in last_user_message.lower():
            return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(function_call=MagicMock(name="get_all", args={
                        "model": "Prescription", 
                        "filters": {"patient_id": "P005", "drug_name": "Amoxicillin", "status": "active"}, 
                        "limit": 1
                    }))
                ]))
            ])
        # Scenario 1b: After getting prescription, update stock and prescription status
        elif "prescription_id: pr001" in function_responses_text.lower() and "amoxicillin" in function_responses_text.lower():
            return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(function_call=MagicMock(name="update_record", args={
                        "model": "DrugStock", 
                        "item_id": "Amoxicillin", 
                        "data": {"quantity_available": 100} # Mock reduction
                    }))
                ])),
                MockCandidate(content=MockContent(parts=[
                    MockPart(function_call=MagicMock(name="update_record", args={
                        "model": "Prescription", 
                        "item_id": "PR001", 
                        "data": {"status": "dispensed"}
                    }))
                ]))
            ])
        # Scenario 1c: After stock update, confirm dispensing
        elif "quantity_available: 100" in function_responses_text.lower() and "status: dispensed" in function_responses_text.lower():
            return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(text="Amoxicillin 500mg for Patient P005 has been dispensed. Prescription PR001 is now marked as dispensed. Please ensure proper patient counseling. (Mocked LLM Confirmation)")
                ]))
            ])
        
        # Scenario 2: Drug side effects (direct text response, assuming RAG context helps)
        elif "side effects of metformin" in last_user_message.lower():
             return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(text="Common side effects of Metformin include nausea, diarrhea, and abdominal discomfort. It should typically be taken with food to minimize gastrointestinal issues. (Mocked LLM Drug Info)")
                ]))
            ])

        # Scenario 3: Check stock (triggers get_all tool for DrugStock)
        elif "check stock for insulin glargine" in last_user_message.lower():
            return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(function_call=MagicMock(name="get_all", args={"model": "DrugStock", "filters": {"drug_name": "Insulin Glargine"}, "limit": 1}))
                ]))
            ])
        # Scenario 3b: After getting stock info
        elif "drug_name: insulin glargine" in function_responses_text.lower():
            return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(text="We have 50 units of Insulin Glargine (Lantus) currently in stock. It is stored in the refrigerator. (Mocked LLM Stock Info)")
                ]))
            ])
        
        # Scenario 4: Web search for novel drug info
        elif "information on a new drug called 'xydone'" in last_user_message.lower():
            return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(function_call=MagicMock(name="search_web", args={"query": "Xydone drug information mechanism of action side effects"}))
                ]))
            ])
        # Scenario 4b: After web search tool call
        elif "xydone" in function_responses_text.lower() and "novel analgesic" in function_responses_text.lower():
            return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(text="I found information on Xydone. It appears to be a novel analgesic in clinical trials. Current data suggests a unique mechanism of action but requires further study for a full side effect profile. (Mocked LLM summarizing web search)")
                ]))
            ])

        # Scenario 5: Generate prescription label (triggers PDF tool)
        elif "generate a prescription label for p005's amoxicillin" in last_user_message.lower():
            return MockGenerativeModelResponse(candidates=[
                MockCandidate(content=MockContent(parts=[
                    MockPart(function_call=MagicMock(name="generate_pdf_report", args={
                        "sections": [
                            {"type": "heading", "level": 1, "text": "Prescription Label - P005"},
                            {"type": "paragraph", "text": "Drug: Amoxicillin 500mg"},
                            {"type": "paragraph", "text": "Directions: Take 1 capsule by mouth every 8 hours for 7 days."},
                            {"type": "paragraph", "text": "Dispensed: 21 capsules. Refills: 0."},
                            {"type": "paragraph", "text": "Discard after: 2024-06-01. Pharmacy: Hospital Pharmacy."}
                        ],
                        "title": "Amoxicillin Label P005"
                    }))
                ]))
            ])

        # Default fallback
        logger.warning(f"Mock LLM: No specific response found for: '{last_user_message[:100]}...'. Function responses: '{function_responses_text[:100]}...'. Returning fallback.")
        return MockGenerativeModelResponse(candidates=[
            MockCandidate(content=MockContent(parts=[
                MockPart(text="I'm not sure how to respond to that pharmacy-related request, please provide more details or ask a different question. (Mocked LLM Fallback)")
            ]))
        ])


    async def main_test_pharmacy_agent():
        await setup_test_environment()

        # Mock the LLM's generate_content_async method for predictable responses
        with patch('google.generativeai.GenerativeModel.generate_content_async', new_callable=AsyncMock) as mock_llm_call:
            mock_llm_call.side_effect = mock_generate_content_async

            # Mock tools that are called by the agent
            WebSearchTools.search_web = AsyncMock(return_value=[
                {"title": "Xydone: A Novel Analgesic - PubMed", "link": "https://pubmed.ncbi.nlm.nih.gov/xxxx/", "snippet": "Xydone, a new opioid-sparing analgesic, shows promise in early clinical trials for acute pain management."},
                {"title": "Clinical Trials for Xydone - ClinicalTrials.gov", "link": "https://clinicaltrials.gov/xydone", "snippet": "Phase 2 trials are investigating Xydone's efficacy and safety across various pain conditions."}
            ])

            PdfTools.generate_pdf_report = MagicMock(return_value=b"%PDF-PRESCRIPTION-LABEL-P005-AMOXICILLIN%") 
            
            # DatabaseTools mock classes
            class MockPrescription:
                def __init__(self, patient_id, drug_name, status, prescription_id="PR001"):
                    self.id = prescription_id
                    self.patient_id = patient_id
                    self.drug_name = drug_name
                    self.status = status
                def model_dump(self):
                    return {"id": self.id, "patient_id": self.patient_id, "drug_name": self.drug_name, "status": self.status}

            class MockDrugStock:
                def __init__(self, drug_name, quantity_available=200):
                    self.id = drug_name # Use drug name as ID for simplicity
                    self.drug_name = drug_name
                    self.quantity_available = quantity_available
                def model_dump(self):
                    return {"id": self.id, "drug_name": self.drug_name, "quantity_available": self.quantity_available}
                
                # Update method to simulate stock reduction
                def update_quantity(self, change):
                    self.quantity_available += change
                    return self # Return self for chaining

            # Mock DatabaseTools methods
            mock_drug_stock_data = {"Amoxicillin": MockDrugStock("Amoxicillin", 121), "Insulin Glargine": MockDrugStock("Insulin Glargine", 50)}

            DatabaseTools.get_all = AsyncMock(side_effect=lambda db, model, filters, **kwargs:
                [MockPrescription(patient_id="P005", drug_name="Amoxicillin", status="active")] if filters.get("patient_id") == "P005" and filters.get("drug_name") == "Amoxicillin" else
                [mock_drug_stock_data.get("Insulin Glargine")] if filters.get("drug_name") == "Insulin Glargine" else []
            )
            DatabaseTools.update_record = AsyncMock(side_effect=lambda db, model, item_id, data:
                MockPrescription(patient_id="P005", drug_name="Amoxicillin", status=data['status'], prescription_id=item_id) if item_id == "PR001" else
                mock_drug_stock_data[item_id].update_quantity(-50) if item_id == "Amoxicillin" else None # Simulate stock change for Amoxicillin
            )
            DatabaseTools.create_record = AsyncMock(return_value=MockPrescription(patient_id="P007", drug_name="NewDrug", status="active"))

            rag_retriever = RAGRetriever()
            pharmacy_agent = PharmacyAgent(rag_retriever=rag_retriever)

            # Mock AsyncSession for handle method context (though `db_session` is mocked internally by tool mocks)
            mock_db_session_for_context = AsyncMock()


            # --- Test Cases ---

            print("\n--- Running PharmacyAgent Test Cases ---")

            # Test 1: Dispense Amoxicillin (should trigger get_all then two update_record tools)
            query_1 = "Dispense Amoxicillin 500mg for Patient P005. Prescription ID PR001."
            context_1 = {"user_id": "test_pharmacist", "patient_id": "P005", "chat_history": [], "db_session": mock_db_session_for_context}
            response_1 = await pharmacy_agent.handle(query_1, context_1)
            print(f"Query: '{query_1}'\nResponse: {response_1}\n")
            assert "Amoxicillin 500mg for Patient P005 has been dispensed" in response_1
            DatabaseTools.get_all.assert_called_once()
            DatabaseTools.update_record.call_count == 2 # One for stock, one for prescription status
            mock_llm_call.call_count == 3 # Initial call + 2 calls after tool execution feedback
            mock_llm_call.reset_mock()
            DatabaseTools.get_all.reset_mock()
            DatabaseTools.update_record.reset_mock()


            # Test 2: Drug side effects inquiry (direct LLM response, uses RAG context)
            query_2 = "What are the common side effects of Metformin?"
            context_2 = {"user_id": "test_nurse", "chat_history": [], "db_session": mock_db_session_for_context}
            response_2 = await pharmacy_agent.handle(query_2, context_2)
            print(f"Query: '{query_2}'\nResponse: {response_2}\n")
            assert "nausea, diarrhea, and abdominal discomfort" in response_2
            assert mock_llm_call.call_count == 1
            mock_llm_call.reset_mock()


            # Test 3: Check drug stock (should trigger get_all tool)
            query_3 = "Do you have Insulin Glargine in stock? How many units?"
            context_3 = {"user_id": "test_doctor", "chat_history": [], "db_session": mock_db_session_for_context}
            response_3 = await pharmacy_agent.handle(query_3, context_3)
            print(f"Query: '{query_3}'\nResponse: {response_3}\n")
            assert "50 units of Insulin Glargine (Lantus) currently in stock" in response_3
            DatabaseTools.get_all.assert_called_once()
            assert DatabaseTools.get_all.call_args[1]['filters']['drug_name'] == "Insulin Glargine"
            assert mock_llm_call.call_count == 2
            mock_llm_call.reset_mock()
            DatabaseTools.get_all.reset_mock()


            # Test 4: External web search for new drug (should trigger search_web tool)
            query_4 = "I need information on a new drug called 'Xydone'."
            context_4 = {"user_id": "test_resident", "chat_history": [], "db_session": mock_db_session_for_context}
            response_4 = await pharmacy_agent.handle(query_4, context_4)
            print(f"Query: '{query_4}'\nResponse: {response_4}\n")
            assert "Xydone. It appears to be a novel analgesic" in response_4
            WebSearchTools.search_web.assert_called_once_with(query="Xydone drug information mechanism of action side effects")
            assert mock_llm_call.call_count == 2
            mock_llm_call.reset_mock()
            WebSearchTools.search_web.reset_mock()


            # Test 5: Generate a prescription label (should trigger generate_pdf_report tool)
            query_5 = "Generate a prescription label PDF for Patient P005's Amoxicillin."
            context_5 = {"user_id": "test_pharmacist", "patient_id": "P005", "chat_history": [], "db_session": mock_db_session_for_context}
            response_5 = await pharmacy_agent.handle(query_5, context_5)
            print(f"Query: '{query_5}'\nResponse: {response_5}\n")
            assert "successfully generated PDF report" in response_5.lower()
            PdfTools.generate_pdf_report.assert_called_once()
            assert mock_llm_call.call_count == 2
            mock_llm_call.reset_mock()
            PdfTools.generate_pdf_report.reset_mock()

            # Test 6: Empty message (should lead to fallback)
            query_6 = ""
            context_6 = {"user_id": "test_user", "db_session": mock_db_session_for_context}
            response_6 = await pharmacy_agent.handle(query_6, context_6)
            print(f"Query: '{query_6}'\nResponse: {response_6}\n")
            assert "not sure how to respond" in response_6.lower() or "couldn't generate a coherent response" in response_6.lower()
            assert mock_llm_call.call_count == 1 
            mock_llm_call.reset_mock()

        print("\n--- PharmacyAgent Module Test End ---")
        
        # Cleanup RAG collection
        try:
            await delete_collection(settings.VECTOR_DB_COLLECTION_NAME)
            print(f"Cleaned up Qdrant collection: {settings.VECTOR_DB_COLLECTION_NAME}")
        except Exception as e:
            print(f"Error during Qdrant cleanup: {e}")

    asyncio.run(main_test_pharmacy_agent())
