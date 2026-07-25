import logging
import json
import re
from typing import Dict, Any, List, Optional, Type
from abc import ABC, abstractmethod

import google.generativeai as genai
from google.generativeai.types import GenerationConfig
from pydantic import BaseModel, Field, ValidationError

from app.config import settings
from app.rag.retriever import RAGRetriever, RetrievedDocument
from app.tools.database import DatabaseTools # Example tool - could be used by agents
from app.tools.search import WebSearchTools   # Example tool - could be used by agents
from app.tools.pdf import PdfTools           # Example tool - could be used by agents

logger = logging.getLogger(__name__)

# --- BaseAgent Definition (Ideally in app/agents/base.py) ---
# This minimal BaseAgent is defined here for the RouterAgent to inherit from.
# In a real project, this would be in its own file: app/agents/base.py.

# Load the base system prompt once from the file
try:
    with open("app/prompts/system_prompt.txt", "r") as f:
        BASE_SYSTEM_PROMPT = f.read()
except FileNotFoundError:
    logger.error("app/prompts/system_prompt.txt not found. Agent prompts will use a generic fallback.")
    BASE_SYSTEM_PROMPT = (
        "You are an intelligent agent operating within a sophisticated hospital multi-agent system. "
        "Your primary goal is to contribute to efficient hospital operations, provide excellent "
        "patient care, and ensure the well-being and safety of all patients. "
        "Always prioritize patient safety, accuracy, and confidentiality."
    )

# Global flag to check if genai is configured to prevent redundant calls.
_genai_configured: bool = False

def _configure_genai_once() -> None:
    """
    Configures the Google Generative AI client only once using API key from settings.
    Raises ValueError if API key is missing.
    """
    global _genai_configured
    if _genai_configured:
        return
    
    if not settings.GEMINI_API_KEY:
        logger.error(
            "GEMINI_API_KEY is not set in settings. "
            "LLM operations will fail. Please configure it."
        )
        raise ValueError("GEMINI_API_KEY is missing. Cannot configure Generative AI client.")

    try:
        genai.configure(api_key=settings.GEMINI_API_KEY)
        _genai_configured = True
        logger.info("Google Generative AI client configured successfully.")
    except Exception as e:
        logger.error(f"Failed to configure Google Generative AI client: {e}", exc_info=True)
        raise # Re-raise to indicate a critical setup failure


class BaseAgent(ABC):
    """
    Abstract base class for all LLM-backed agents in the hospital system.

    Provides common functionality like LLM interaction, access to RAG,
    and a structured way to handle incoming messages. All concrete agents
    must inherit from this class and implement the `handle` method.
    """
    def __init__(self, name: str, description: str, system_prompt_override: Optional[str] = None):
        """
        Initializes the BaseAgent.

        Args:
            name: The unique name of the agent.
            description: A brief description of the agent's responsibilities.
            system_prompt_override: An optional string to override the default system prompt.
                                    If None, the `BASE_SYSTEM_PROMPT` from `app/prompts/system_prompt.txt` is used.
        """
        try:
            _configure_genai_once() # Ensure GEMINI client is configured at agent instantiation
        except ValueError as e:
            logger.error(f"Agent '{name}' failed to initialize due to missing Gemini API key: {e}")
            # Depending on application needs, might raise or continue with limited functionality
            pass # Allow initialization to proceed, but LLM calls will fail.

        self.name = name
        self.description = description
        # Combine the base system prompt with any agent-specific override
        self.system_prompt = BASE_SYSTEM_PROMPT
        if system_prompt_override:
            self.system_prompt += "\n\n" + system_prompt_override
        
        # Initialize LLM with default config. Temperature, top_p, top_k can be adjusted.
        # system_instruction is set here.
        self.llm = genai.GenerativeModel(
            model_name=settings.GEMINI_MODEL_NAME,
            generation_config=GenerationConfig(temperature=0.4, top_p=0.8, top_k=30), # More deterministic for agents
            system_instruction=self.system_prompt
        )
        self.rag_retriever: Optional[RAGRetriever] = None 
        
        # Provide access to general tools. Specific agents might only need a subset.
        self.db_tools = DatabaseTools
        self.web_search_tools = WebSearchTools
        self.pdf_tools = PdfTools

        logger.info(f"BaseAgent '{self.name}' initialized.")

    def set_rag_retriever(self, retriever: RAGRetriever) -> None:
        """
        Sets the RAG retriever instance for the agent.

        Args:
            retriever: An instance of `RAGRetriever`.
        """
        self.rag_retriever = retriever
        logger.debug(f"RAGRetriever set for agent '{self.name}'.")

    @abstractmethod
    async def handle(self, message: str, context: Dict[str, Any]) -> str:
        """
        Abstract method to be implemented by concrete agents for handling messages.

        Args:
            message: The incoming message or query for the agent.
            context: A dictionary containing contextual information (e.g., chat history,
                     patient ID, current user, etc.).

        Returns:
            A string response from the agent.
        """
        pass

    async def _send_to_llm(
        self, 
        prompt_messages: List[Dict[str, Any]],
        tools: Optional[List[Any]] = None,
        output_parser: Optional[Type[BaseModel]] = None
    ) -> str:
        """
        Internal helper to send a list of messages to the LLM.

        Args:
            prompt_messages: A list of message dictionaries, typically in the format
                             `[{"role": "user", "parts": ["text"]}, ...]`.
                             Can also include tool_code and tool_responses in specific scenarios.
            tools: An optional list of tool definitions the LLM can call.
            output_parser: An optional Pydantic model to parse and validate the LLM's JSON output.
                           If provided, the LLM is implicitly instructed to generate JSON conforming
                           to the schema.

        Returns:
            The text (or JSON string if output_parser is used) response from the LLM.

        Raises:
            ValueError: If the LLM call fails, returns an unexpected response, or JSON validation fails.
        """
        if not _genai_configured:
            raise ValueError("Google Generative AI client is not configured. Cannot send to LLM.")

        messages_to_send = list(prompt_messages) # Create a mutable copy

        if output_parser:
            # Append a clear instruction to the last user message part to enforce JSON output.
            json_instruction = f"""
            Your response MUST be a JSON object that strictly adheres to the following Pydantic schema:
            {json.dumps(output_parser.model_json_schema(), indent=2)}
            Do NOT include any other text, reasoning, or markdown outside the JSON object.
            """
            
            # Find the last 'user' role message and append the instruction to its 'parts'
            last_user_message_idx = -1
            for i in reversed(range(len(messages_to_send))):
                if messages_to_send[i].get("role") == "user":
                    last_user_message_idx = i
                    break
            
            if last_user_message_idx != -1:
                # Ensure 'parts' exists and is a list
                if "parts" not in messages_to_send[last_user_message_idx]:
                    messages_to_send[last_user_message_idx]["parts"] = []
                # Append the instruction as a new part
                messages_to_send[last_user_message_idx]["parts"].append(json_instruction)
            else:
                # If no user message exists, prepend one with the instruction
                messages_to_send.insert(0, {"role": "user", "parts": [json_instruction]})

            logger.debug(f"Added JSON output instruction for schema {output_parser.__name__} for agent '{self.name}'.")

        try:
            response = await self.llm.generate_content_async(
                contents=messages_to_send,
                tools=tools
            )
            
            if response and response.candidates and response.candidates[0].content.parts:
                llm_raw_response_parts = [part.text for part in response.candidates[0].content.parts if part.text]
                llm_raw_response_text = "".join(llm_raw_response_parts).strip()

                # Check for tool_code in the response. If output_parser is used, this is usually unexpected.
                if any(part.function_call for part in response.candidates[0].content.parts):
                    logger.warning(
                        f"LLM for '{self.name}' suggested a function call despite explicit JSON request "
                        f"(output_parser={output_parser.__name__}). Attempting to parse text anyway."
                    )

                if output_parser:
                    # Attempt to extract JSON from markdown code block if LLM wrapped it
                    json_match = re.search(r"```json\n(.*?)```", llm_raw_response_text, re.DOTALL)
                    if json_match:
                        json_string_to_parse = json_match.group(1).strip()
                        logger.debug(f"Extracted JSON from markdown block for agent '{self.name}'.")
                    else:
                        json_string_to_parse = llm_raw_response_text
                        logger.debug(f"Parsing raw LLM text as JSON for agent '{self.name}'.")

                    try:
                        json_data = json.loads(json_string_to_parse)
                        validated_output = output_parser.model_validate(json_data)
                        return validated_output.model_dump_json() # Return as JSON string
                    except (json.JSONDecodeError, ValidationError) as parse_error:
                        logger.error(
                            f"LLM output for '{self.name}' did not conform to schema "
                            f"'{output_parser.__name__}': {llm_raw_response_text}. Error: {parse_error}"
                        )
                        raise ValueError(
                            f"LLM output parsing failed for agent '{self.name}': {parse_error}. "
                            f"Raw response (first 200 chars): {llm_raw_response_text[:200]}"
                        ) from parse_error
                else:
                    return llm_raw_response_text
            
            logger.warning(f"LLM returned no content parts for agent '{self.name}'. Response: {response}")
            return "I couldn't generate a response."

        except Exception as e:
            logger.error(f"LLM call failed for agent '{self.name}': {e}", exc_info=True)
            raise ValueError(f"LLM generation error: {e}")

# --- End BaseAgent Definition ---


# --- RouterAgent Specific Schemas and Prompt ---

class RoutingDecision(BaseModel):
    """
    Pydantic schema for the structured output expected from the RouterAgent's LLM,
    indicating which agent should handle the incoming message.
    """
    target_agent_name: str = Field(
        ...,
        description="The name of the agent to route the message to. Must be one of the available agents."
    )
    reasoning: str = Field(
        ...,
        description="A brief explanation for why this agent was chosen, considering the message and context."
    )
    message_to_target: str = Field(
        ...,
        description="The original message, potentially refined or summarized, to be passed to the target agent."
    )

ROUTER_AGENT_PROMPT = """
You are the central Router Agent in a hospital multi-agent system. Your critical role is to analyze incoming messages and intelligently determine which specialized agent is best suited to handle the request.

Your goal is to ensure messages are efficiently directed to the correct recipient for optimal system performance and patient care.

Available Agents and their responsibilities:
{available_agents_descriptions}

Current Request Context:
- Incoming Message: {current_message}
- Chat History (if available, most recent first):
{chat_history}
- Patient-specific or relevant policy context from RAG (if available):
{rag_context}

Based on the message and the provided context, you MUST decide the appropriate target agent from the list above.
Consider the agent's description and current context carefully.
Prioritize routing to the agent that can directly resolve or take action on the request.
"""


class RouterAgent(BaseAgent):
    """
    The RouterAgent is responsible for receiving all incoming messages and
    dispatching them to the most appropriate specialized agent within the hospital system.

    It uses an LLM to interpret the user's intent and a registry of agents to
    make intelligent routing decisions. It can also leverage RAG to enrich its
    understanding of the context before routing.
    """

    def __init__(self, agents: Dict[str, 'BaseAgent'], rag_retriever: RAGRetriever):
        """
        Initializes the RouterAgent.

        Args:
            agents: A dictionary mapping agent names (strings) to their respective
                    `BaseAgent` instances. The RouterAgent uses this registry to
                    dispatch messages.
            rag_retriever: An instance of `RAGRetriever` to fetch relevant
                           contextual documents for routing decisions.
        """
        super().__init__(
            name="RouterAgent",
            description="Intelligently routes messages to specialized agents like Doctor, Lab, Pharmacy, Patient, or Executive based on the query and context.",
            system_prompt_override=(
                "Your core function is to route messages to the correct agent. "
                "You are the gateway to the hospital system, ensuring that tasks reach the right specialist efficiently."
                "Always provide a clear target agent, reasoning, and a potentially refined message for the target agent."
            )
        )
        self.agents = agents
        self.set_rag_retriever(rag_retriever)
        
        # Compile descriptions of available agents for the LLM prompt
        self.available_agents_descriptions = "\n".join([
            f"- {agent_name}: {agent.description}" for agent_name, agent in agents.items()
        ])

        # Get list of agent names for validation
        self.valid_agent_names = list(agents.keys())
        logger.info(f"RouterAgent initialized with {len(self.agents)} agents: {self.valid_agent_names}.")

    async def handle(self, message: str, context: Dict[str, Any]) -> str:
        """
        Receives an incoming message and routes it to the appropriate agent.

        This method first optionally retrieves relevant context using RAG, then
        prompts an LLM to decide the target agent based on the message, context,
        and available agent descriptions. Finally, it dispatches the message
        to the chosen agent and returns that agent's response.

        Args:
            message: The incoming message string from the user or another system component.
            context: A dictionary containing contextual information, which may include:
                     - 'user_id': The ID of the user sending the message.
                     - 'patient_id': The ID of the patient if the message is patient-specific.
                     - 'chat_history': A list of previous messages in the conversation (role: content).
                     - Any other relevant data for routing.

        Returns:
            A string response from the agent that ultimately handled the message.

        Raises:
            ValueError: If the routing decision cannot be made by the LLM, or
                        if the target agent is not found, or if an LLM error occurs.
        """
        logger.info(f"RouterAgent received message: '{message}' with context: {context.keys()}")

        # 1. Gather RAG context (if applicable and retriever is available)
        rag_context_str = "No specific patient or policy context retrieved."
        patient_id = context.get("patient_id")
        
        # Formulate a RAG query to get relevant context for the routing decision.
        # This helps the router LLM understand the domain and make better routing choices.
        rag_query_text = f"Context for routing decision about: {message}"
        rag_metadata_filters = {}
        if patient_id:
            rag_metadata_filters["patient_id"] = patient_id
            rag_query_text = f"Patient {patient_id} medical history or policy related to: {message}"

        if self.rag_retriever:
            try:
                retrieved_docs: List[RetrievedDocument] = await self.rag_retriever.retrieve(
                    query=rag_query_text,
                    limit=3, # Retrieve a small, focused set of documents for routing context
                    min_score=0.7, # Only consider highly relevant documents
                    metadata_filters=rag_metadata_filters if patient_id else None
                )
                if retrieved_docs:
                    rag_context_str = "Relevant documents from hospital knowledge base:\n" + "\n".join([
                        f"--- Document Source: {doc.metadata.get('source', 'N/A')} "
                        f"(ID: {doc.id}, Score: {doc.score:.2f}, Type: {doc.metadata.get('document_type', 'N/A')})\n"
                        f"{doc.text[:500]}..." # Limit content to keep context succinct
                        for doc in retrieved_docs
                    ])
                logger.debug(f"RouterAgent RAG retrieved {len(retrieved_docs)} documents.")
            except Exception as e:
                logger.warning(f"Failed to retrieve RAG context for RouterAgent, proceeding without it: {e}")
                rag_context_str = "Failed to retrieve RAG context."
        else:
            logger.debug("RAGRetriever not available for RouterAgent.")

        # 2. Prepare the LLM prompt for routing
        chat_history_list = context.get("chat_history", [])
        chat_history_str = "\n".join([f"{msg['role']}: {msg['content']}" for msg in chat_history_list[-3:]]) # Last 3 messages for brevity
        if not chat_history_str:
            chat_history_str = "No prior chat history."
        
        full_router_prompt = ROUTER_AGENT_PROMPT.format(
            available_agents_descriptions=self.available_agents_descriptions,
            current_message=message,
            chat_history=chat_history_str,
            rag_context=rag_context_str,
        )

        # 3. Call the LLM to get the routing decision
        try:
            # We expect the LLM to return JSON directly as per the prompt template
            llm_response_json_str = await self._send_to_llm(
                prompt_messages=[{"role": "user", "parts": [full_router_prompt]}],
                output_parser=RoutingDecision # Directs _send_to_llm to enforce JSON schema
            )
            
            routing_decision = RoutingDecision.model_validate_json(llm_response_json_str)
            logger.info(
                f"LLM decided to route message to '{routing_decision.target_agent_name}'. "
                f"Reasoning: {routing_decision.reasoning[:100]}..."
            )

        except (ValueError, ValidationError) as e:
            logger.error(f"RouterAgent LLM failed to make a valid routing decision (validation/parsing error): {e}", exc_info=True)
            # Fallback for LLM failure: Route to Executive Agent for human review or error handling
            logger.warning("Falling back to ExecutiveAgent due to LLM routing failure.")
            if "ExecutiveAgent" in self.agents:
                executive_message = (
                    f"RouterAgent LLM failed to route message due to invalid output. "
                    f"Original message: '{message}'. Error: {e}. Raw LLM response: {llm_response_json_str[:500] if 'llm_response_json_str' in locals() else 'N/A'} "
                    f"Please review and dispatch manually."
                )
                return await self.agents["ExecutiveAgent"].handle(executive_message, context)
            else:
                raise ValueError(f"RouterAgent could not make a routing decision and ExecutiveAgent is not available: {e}")
        except Exception as e:
            logger.error(f"An unexpected error occurred during RouterAgent LLM call: {e}", exc_info=True)
            # Generic fallback to ExecutiveAgent for other errors during LLM interaction
            if "ExecutiveAgent" in self.agents:
                executive_message = (
                    f"RouterAgent encountered an unexpected LLM error while routing message. "
                    f"Original message: '{message}'. Error: {e}. Please review."
                )
                return await self.agents["ExecutiveAgent"].handle(executive_message, context)
            else:
                raise ValueError(f"RouterAgent encountered an unexpected LLM error and ExecutiveAgent is not available: {e}")

        # 4. Dispatch the message to the target agent
        target_agent_name = routing_decision.target_agent_name
        message_to_target = routing_decision.message_to_target

        if target_agent_name not in self.agents:
            logger.error(f"LLM requested routing to unknown agent: '{target_agent_name}'. Available agents: {self.valid_agent_names}")
            # Fallback for unknown agent: Route to Executive Agent
            if "ExecutiveAgent" in self.agents:
                executive_message = (
                    f"RouterAgent received a routing decision for an unknown agent "
                    f"'{target_agent_name}'. Original message: '{message}'. "
                    f"LLM Reasoning: {routing_decision.reasoning}. Please correct."
                )
                return await self.agents["ExecutiveAgent"].handle(executive_message, context)
            else:
                raise ValueError(f"Target agent '{target_agent_name}' not found and ExecutiveAgent is not available.")

        target_agent = self.agents[target_agent_name]
        logger.debug(f"Dispatching message to {target_agent.name} with refined message: '{message_to_target[:100]}...'")

        # Augment context for the target agent (e.g., add routing trace)
        context["last_routed_by"] = self.name 
        context["router_reasoning"] = routing_decision.reasoning
        
        # Call the target agent's handle method
        try:
            response_from_target = await target_agent.handle(message_to_target, context)
            logger.info(f"Received response from {target_agent.name} after routing.")
            return response_from_target
        except Exception as e:
            logger.error(f"Error handling message by target agent '{target_agent.name}': {e}", exc_info=True)
            # Fallback if target agent fails: Route to Executive Agent
            if "ExecutiveAgent" in self.agents:
                executive_message = (
                    f"Target agent '{target_agent.name}' failed to handle message. "
                    f"Original message: '{message}'. Error: {e}. "
                    f"Router Reasoning: {routing_decision.reasoning}. Please investigate."
                )
                return await self.agents["ExecutiveAgent"].handle(executive_message, context)
            else:
                raise ValueError(f"Target agent '{target_agent.name}' failed and ExecutiveAgent is not available: {e}")


if __name__ == "__main__":
    import asyncio
    import os
    from app.core import logging as core_logging
    from app.rag.vector_store import initialize_vector_store, delete_collection, add_documents
    from app.rag.embeddings import initialize_genai_client

    # --- Setup for isolated testing ---
    # Temporarily override settings with a mock or directly set from env for testing
    class TestSettings(settings.__class__):
        GEMINI_API_KEY: str = os.environ.get("GEMINI_API_KEY", "YOUR_GEMINI_API_KEY_HERE")
        VECTOR_DB_URL: str = os.environ.get("VECTOR_DB_URL", "http://localhost:6333")
        VECTOR_DB_COLLECTION_NAME: str = "test_router_agent_collection"
        LOG_LEVEL: str = "INFO"
        RAG_CHUNK_SIZE: int = 500 # Adjust for testing

    _test_settings_instance = TestSettings()
    settings.GEMINI_API_KEY = _test_settings_instance.GEMINI_API_KEY
    settings.VECTOR_DB_URL = _test_settings_instance.VECTOR_DB_URL
    settings.VECTOR_DB_COLLECTION_NAME = _test_settings_instance.VECTOR_DB_COLLECTION_NAME
    settings.LOG_LEVEL = _test_settings_instance.LOG_LEVEL
    settings.RAG_CHUNK_SIZE = _test_settings_instance.RAG_CHUNK_SIZE

    core_logging.setup_logging() # Ensure logging is set up

    # --- Mock Agents for RouterAgent Test ---
    # These are minimal mocks, in a real app these would be full agent classes.
    class MockDoctorAgent(BaseAgent):
        def __init__(self):
            super().__init__("DoctorAgent", "Manages patient diagnoses, treatment plans, and medical queries.")
            self.responses = {
                "diagnosis": "DoctorAgent: I will provide a diagnosis and treatment plan for your symptoms.",
                "medication": "DoctorAgent: Let me check the medication details and potential interactions.",
                "general": "DoctorAgent: I can help with general medical advice.",
            }
        async def handle(self, message: str, context: Dict[str, Any]) -> str:
            logger.info(f"DoctorAgent received: {message}, Context: {context.get('patient_id')}")
            if "diagnosis" in message.lower() or "symptoms" in message.lower():
                return self.responses["diagnosis"]
            if "medication" in message.lower() or "prescription" in message.lower():
                return self.responses["medication"]
            return self.responses["general"]

    class MockLabAgent(BaseAgent):
        def __init__(self):
            super().__init__("LabAgent", "Processes lab test requests, retrieves results, and explains lab values.")
            self.responses = {
                "order_test": "LabAgent: I am ordering the required lab tests for you.",
                "get_results": "LabAgent: Here are your lab results and their interpretation.",
                "general": "LabAgent: I handle all lab-related inquiries."
            }
        async def handle(self, message: str, context: Dict[str, Any]) -> str:
            logger.info(f"LabAgent received: {message}, Context: {context.get('patient_id')}")
            if "order test" in message.lower() or "blood work" in message.lower():
                return self.responses["order_test"]
            if "results" in message.lower() or "blood sugar" in message.lower():
                return self.responses["get_results"]
            return self.responses["general"]

    class MockPharmacyAgent(BaseAgent):
        def __init__(self):
            super().__init__("PharmacyAgent", "Manages medication dispensing, stock, and drug information.")
            self.responses = {
                "dispense": "PharmacyAgent: Your prescription is ready for pickup.",
                "check_stock": "PharmacyAgent: Checking medication stock and availability.",
                "drug_info": "PharmacyAgent: I can provide information on drug side effects and interactions."
            }
        async def handle(self, message: str, context: Dict[str, Any]) -> str:
            logger.info(f"PharmacyAgent received: {message}, Context: {context.get('patient_id')}")
            if "dispense" in message.lower() or "pickup" in message.lower():
                return self.responses["dispense"]
            if "stock" in message.lower() or "available" in message.lower():
                return self.responses["check_stock"]
            if "side effects" in message.lower() or "drug interactions" in message.lower():
                return self.responses["drug_info"]
            return self.responses["drug_info"]

    class MockPatientAgent(BaseAgent):
        def __init__(self):
            super().__init__("PatientAgent", "Manages patient profiles, appointments, and personal health records.")
            self.responses = {
                "profile_update": "PatientAgent: I've updated your patient profile.",
                "appointment": "PatientAgent: Let's schedule your appointment.",
                "records": "PatientAgent: Accessing your health records.",
                "general": "PatientAgent: I can help manage your patient information."
            }
        async def handle(self, message: str, context: Dict[str, Any]) -> str:
            logger.info(f"PatientAgent received: {message}, Context: {context.get('patient_id')}")
            if "update profile" in message.lower() or "change address" in message.lower():
                return self.responses["profile_update"]
            if "appointment" in message.lower() or "schedule visit" in message.lower():
                return self.responses["appointment"]
            if "records" in message.lower() or "medical history" in message.lower():
                return self.responses["records"]
            return self.responses["general"]

    class MockExecutiveAgent(BaseAgent):
        def __init__(self):
            super().__init__("ExecutiveAgent", "Oversees hospital operations, resource allocation, and handles critical incidents or unroutable requests.")
        async def handle(self, message: str, context: Dict[str, Any]) -> str:
            logger.info(f"ExecutiveAgent received (fallback): {message}, Context: {context.get('patient_id')}")
            return f"ExecutiveAgent: This request requires executive attention or manual review. Message: '{message[:100]}...'"
            
    async def main_test_router_agent():
        """
        Main function to run comprehensive tests for the RouterAgent module.
        """
        print("\n--- RouterAgent Module Test Start ---")

        if settings.GEMINI_API_KEY == "YOUR_GEMINI_API_KEY_HERE":
            print("\nWARNING: GEMINI_API_KEY is not set. RouterAgent LLM calls will fail.")
            print("Please set the GEMINI_API_KEY environment variable for real tests.")
            return

        if "localhost:6333" in settings.VECTOR_DB_URL:
            print("\nNOTE: Ensure Qdrant is running locally at "
                  f"{settings.VECTOR_DB_URL} for these tests to connect.")
            print("  You can run Qdrant with `docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant`")
        
        # 0. Initialize RAG components and mock agents
        print("\n--- Test Setup: Initializing RAG and Mock Agents ---")
        try:
            initialize_genai_client()
            await delete_collection(settings.VECTOR_DB_COLLECTION_NAME)
            await initialize_vector_store()
            rag_retriever = RAGRetriever()
        except Exception as e:
            print(f"Failed to initialize RAG components: {e}")
            print("Skipping RouterAgent tests due to RAG setup failure.")
            return

        # Add some sample documents to RAG for the router to potentially use
        sample_docs = [
            ("Patient P001 has type 2 diabetes and hypertension. Medications include Metformin.", {"patient_id": "P001", "source": "patient_record", "document_type": "diagnosis"}),
            ("Hospital policy requires all lab tests to be approved by a doctor.", {"source": "hospital_policy", "document_type": "lab_procedure"}),
            ("Pharmacy hours are 8 AM to 6 PM. Emergency prescriptions can be processed via on-call pharmacist.", {"source": "hospital_policy", "document_type": "pharmacy_hours"}),
            ("Patient P002 needs a follow-up appointment for their cardiology check-up next week.", {"patient_id": "P002", "source": "patient_record", "document_type": "appointment_note"}),
            ("Doctor Agent specializes in medical inquiries, symptoms, and treatment. Lab Agent handles tests.", {"source": "agent_capabilities", "document_type": "agent_info"}),
        ]
        await add_documents([doc[0] for doc in sample_docs], [doc[1] for doc in sample_docs])
        print(f"Added {len(sample_docs)} sample documents to RAG.")

        # Instantiate mock agents
        doctor_agent = MockDoctorAgent()
        lab_agent = MockLabAgent()
        pharmacy_agent = MockPharmacyAgent()
        patient_agent = MockPatientAgent()
        executive_agent = MockExecutiveAgent() # Critical for fallbacks

        all_agents = {
            doctor_agent.name: doctor_agent,
            lab_agent.name: lab_agent,
            pharmacy_agent.name: pharmacy_agent,
            patient_agent.name: patient_agent,
            executive_agent.name: executive_agent,
        }

        router_agent = RouterAgent(agents=all_agents, rag_retriever=rag_retriever)
        print("Mock agents and RouterAgent initialized.")
        print("-" * 30)

        async def run_router_test(query: str, patient_id: Optional[str] = None, expected_agent: Optional[str] = None):
            context = {"user_id": "test_user", "chat_history": []}
            if patient_id:
                context["patient_id"] = patient_id
            
            print(f"\n--- Routing Test: '{query}' (Patient ID: {patient_id or 'N/A'}) ---")
            try:
                response = await router_agent.handle(query, context)
                print(f"RouterAgent dispatched to and received: {response}")
                if expected_agent:
                    assert response.startswith(f"{expected_agent}:"), f"Expected response from {expected_agent}, got: {response[:30]}..."
                print(f"✅ Test Passed: Message routed successfully.")
            except Exception as e:
                print(f"❌ Test Failed: An error occurred: {e}")
            print("-" * 30)

        # Test Cases
        await run_router_test("I have a fever and cough, what should I do?", expected_agent="DoctorAgent")
        await run_router_test("I need to order a blood test.", expected_agent="LabAgent")
        await run_router_test("Can I pick up my prescription for ibuprofen?", expected_agent="PharmacyAgent")
        await run_router_test("I want to update my contact information.", expected_agent="PatientAgent")
        await run_router_test("What are the side effects of paracetamol?", expected_agent="PharmacyAgent")
        await run_router_test("How long do I need to fast before a blood sugar test?", expected_agent="LabAgent")
        await run_router_test("When is my next cardiology appointment?", patient_id="P002", expected_agent="PatientAgent")
        await run_router_test("My patient P001 needs medication for diabetes.", patient_id="P001", expected_agent="DoctorAgent")
        await run_router_test("There's a critical system malfunction, what's the protocol?", expected_agent="ExecutiveAgent")
        await run_router_test("I need details on patient P001's diagnosis.", patient_id="P001", expected_agent="DoctorAgent")

        # Test case for LLM routing failure (mocked by an invalid agent name in routing decision)
        # To test this, we would need to mock the _send_to_llm method to return malformed JSON
        # or a RoutingDecision with an invalid agent name. For now, rely on ExecutiveAgent fallback if LLM makes an error.
        # A direct way to simulate LLM failure is difficult without mocking `_send_to_llm`'s internal logic
        # or `genai.generate_content_async`. We trust the error handling path is covered if an error is raised.

        print("\n--- RouterAgent Module Test End ---")
        
        # Cleanup
        try:
            await delete_collection(settings.VECTOR_DB_COLLECTION_NAME)
            print(f"Cleaned up Qdrant collection: {settings.VECTOR_DB_COLLECTION_NAME}")
        except Exception as e:
            print(f"Error during Qdrant cleanup: {e}")

    asyncio.run(main_test_router_agent())
