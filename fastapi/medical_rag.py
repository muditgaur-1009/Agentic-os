import asyncio
import logging
from typing import Dict, List, Optional, Any, Annotated
from datetime import datetime
import uuid

from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolExecutor
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Pydantic Models
class MedicalQuery(BaseModel):
    query: str = Field(..., description="Medical question or query")
    patient_context: Optional[str] = Field(None, description="Patient context if available")
    specialty: Optional[str] = Field(None, description="Medical specialty context")

class QueryResponse(BaseModel):
    query_id: str
    response: str
    confidence: float
    sources: List[str]
    reasoning_steps: List[str]
    timestamp: datetime

class AgentState(BaseModel):
    messages: List[Any] = []
    query: str = ""
    patient_context: str = ""
    specialty: str = ""
    retrieved_docs: List[Document] = []
    analysis_result: str = ""
    confidence: float = 0.0
    reasoning_steps: List[str] = []
    sources: List[str] = []
    next_action: str = ""

# Medical Knowledge Tools
class MedicalKnowledgeBase:
    def __init__(self):
        self.embeddings = OpenAIEmbeddings()
        self.vector_store = None
        self._initialize_knowledge_base()
    
    def _initialize_knowledge_base(self):
        """Initialize with sample medical documents"""
        # In production, load from medical databases, textbooks, guidelines
        sample_docs = [
            "Hypertension is defined as systolic blood pressure ≥140 mmHg or diastolic ≥90 mmHg. First-line treatments include ACE inhibitors, ARBs, thiazide diuretics, and calcium channel blockers.",
            "Type 2 diabetes mellitus is characterized by insulin resistance and relative insulin deficiency. Management includes lifestyle modifications, metformin as first-line therapy, and additional agents as needed.",
            "Acute myocardial infarction presents with chest pain, shortness of breath, and ECG changes. Immediate treatment includes aspirin, clopidogrel, and urgent revascularization.",
            "Pneumonia diagnosis requires chest X-ray showing infiltrates. Treatment depends on severity and includes antibiotics like amoxicillin for outpatient or broader spectrum for hospitalized patients.",
            "Chronic kidney disease is defined by GFR <60 mL/min/1.73m² for >3 months. Management includes blood pressure control, diabetes management, and monitoring for complications.",
        ]
        
        documents = [Document(page_content=doc, metadata={"source": f"medical_kb_{i}"}) 
                    for i, doc in enumerate(sample_docs)]
        
        self.vector_store = FAISS.from_documents(documents, self.embeddings)

    def search(self, query: str, k: int = 5) -> List[Document]:
        """Search medical knowledge base"""
        if self.vector_store:
            return self.vector_store.similarity_search(query, k=k)
        return []

# Initialize components
knowledge_base = MedicalKnowledgeBase()
llm = ChatOpenAI(temperature=0, model="gpt-4")

@tool
def search_medical_knowledge(query: str) -> List[str]:
    """Search medical knowledge base for relevant information"""
    docs = knowledge_base.search(query)
    return [doc.page_content for doc in docs]

@tool
def analyze_patient_symptoms(symptoms: str, context: str = "") -> str:
    """Analyze patient symptoms and provide differential diagnosis"""
    prompt = f"""
    Analyze the following symptoms: {symptoms}
    Patient context: {context}
    
    Provide a structured analysis including:
    1. Most likely diagnoses (differential diagnosis)
    2. Recommended tests or examinations
    3. Red flags to watch for
    4. When to seek immediate medical attention
    
    Important: This is for educational purposes only and should not replace professional medical advice.
    """
    response = llm.invoke([HumanMessage(content=prompt)])
    return response.content

@tool
def check_drug_interactions(medications: str) -> str:
    """Check for potential drug interactions"""
    # Simplified interaction checker - in production, use comprehensive drug database
    prompt = f"""
    Check for potential interactions between these medications: {medications}
    
    Provide:
    1. Potential interactions
    2. Severity levels
    3. Recommendations for monitoring
    4. Alternative medications if severe interactions exist
    """
    response = llm.invoke([HumanMessage(content=prompt)])
    return response.content

# Create tool executor
tools = [search_medical_knowledge, analyze_patient_symptoms, check_drug_interactions]
tool_executor = ToolExecutor(tools)

# Agent Nodes
def query_analyzer(state: AgentState) -> AgentState:
    """Analyze the incoming query to determine appropriate action"""
    query = state.query
    
    # Determine query type and next action
    analysis_prompt = f"""
    Analyze this medical query: "{query}"
    
    Determine the most appropriate action:
    1. "search_knowledge" - for general medical information queries
    2. "analyze_symptoms" - for symptom analysis and diagnosis
    3. "check_interactions" - for drug interaction queries
    4. "comprehensive_analysis" - for complex multi-part queries
    
    Return only the action name.
    """
    
    response = llm.invoke([HumanMessage(content=analysis_prompt)])
    next_action = response.content.strip().lower()
    
    state.next_action = next_action
    state.reasoning_steps.append(f"Query analyzed: determined action as {next_action}")
    
    return state

def knowledge_retriever(state: AgentState) -> AgentState:
    """Retrieve relevant medical knowledge"""
    docs = knowledge_base.search(state.query)
    state.retrieved_docs = docs
    state.sources = [doc.metadata.get("source", "unknown") for doc in docs]
    state.reasoning_steps.append(f"Retrieved {len(docs)} relevant documents")
    
    return state

def medical_analyzer(state: AgentState) -> AgentState:
    """Perform medical analysis based on query type"""
    if state.next_action == "analyze_symptoms":
        result = analyze_patient_symptoms.invoke({
            "symptoms": state.query,
            "context": state.patient_context
        })
    elif state.next_action == "check_interactions":
        result = check_drug_interactions.invoke({"medications": state.query})
    else:
        # General knowledge search and analysis
        knowledge_results = search_medical_knowledge.invoke({"query": state.query})
        
        analysis_prompt = f"""
        Based on this medical query: "{state.query}"
        Patient context: {state.patient_context}
        Specialty: {state.specialty}
        
        Relevant knowledge:
        {chr(10).join(knowledge_results)}
        
        Provide a comprehensive, accurate medical response. Include:
        1. Direct answer to the query
        2. Important clinical considerations
        3. When to consult healthcare professionals
        4. Confidence level in the response
        
        Remember: This is for educational purposes and should not replace professional medical consultation.
        """
        
        response = llm.invoke([HumanMessage(content=analysis_prompt)])
        result = response.content
    
    state.analysis_result = result
    state.reasoning_steps.append("Completed medical analysis")
    
    return state

def confidence_assessor(state: AgentState) -> AgentState:
    """Assess confidence in the response"""
    confidence_prompt = f"""
    Assess the confidence level (0.0 to 1.0) for this medical response:
    Query: {state.query}
    Response: {state.analysis_result}
    Available sources: {len(state.sources)}
    
    Consider:
    - Clarity and specificity of the query
    - Quality and relevance of available information
    - Complexity of the medical topic
    - Potential for ambiguity or multiple interpretations
    
    Return only a confidence score between 0.0 and 1.0.
    """
    
    response = llm.invoke([HumanMessage(content=confidence_prompt)])
    try:
        confidence = float(response.content.strip())
        state.confidence = max(0.0, min(1.0, confidence))
    except:
        state.confidence = 0.7  # Default moderate confidence
    
    state.reasoning_steps.append(f"Assessed confidence: {state.confidence}")
    
    return state

def response_formatter(state: AgentState) -> AgentState:
    """Format the final response"""
    formatted_response = f"""
Medical Analysis Response:

{state.analysis_result}

Clinical Considerations:
- This information is for educational purposes only
- Always consult healthcare professionals for medical decisions
- Individual cases may vary significantly
- Consider patient-specific factors and contraindications

Confidence Level: {state.confidence:.2f}
Sources: {len(state.sources)} medical references consulted
    """
    
    state.analysis_result = formatted_response
    state.reasoning_steps.append("Formatted final response")
    
    return state

# Build the graph
def build_medical_agent_graph():
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("analyze_query", query_analyzer)
    workflow.add_node("retrieve_knowledge", knowledge_retriever)
    workflow.add_node("analyze_medical", medical_analyzer)
    workflow.add_node("assess_confidence", confidence_assessor)
    workflow.add_node("format_response", response_formatter)
    
    # Add edges
    workflow.set_entry_point("analyze_query")
    workflow.add_edge("analyze_query", "retrieve_knowledge")
    workflow.add_edge("retrieve_knowledge", "analyze_medical")
    workflow.add_edge("analyze_medical", "assess_confidence")
    workflow.add_edge("assess_confidence", "format_response")
    workflow.add_edge("format_response", END)
    
    return workflow.compile()

# Initialize the agent
medical_agent = build_medical_agent_graph()

# FastAPI Application
app = FastAPI(
    title="Medical RAG Agentic API",
    description="AI-powered medical information retrieval and analysis system",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory storage (use database in production)
query_history: Dict[str, QueryResponse] = {}

@app.post("/medical-query", response_model=QueryResponse)
async def process_medical_query(query: MedicalQuery, background_tasks: BackgroundTasks):
    """Process a medical query using the agentic RAG system"""
    try:
        query_id = str(uuid.uuid4())
        
        # Initialize agent state
        initial_state = AgentState(
            query=query.query,
            patient_context=query.patient_context or "",
            specialty=query.specialty or "",
            reasoning_steps=[]
        )
        
        # Run the agent
        result = await asyncio.to_thread(medical_agent.invoke, initial_state)
        
        # Create response
        response = QueryResponse(
            query_id=query_id,
            response=result.analysis_result,
            confidence=result.confidence,
            sources=result.sources,
            reasoning_steps=result.reasoning_steps,
            timestamp=datetime.now()
        )
        
        # Store in history
        query_history[query_id] = response
        
        logger.info(f"Processed medical query {query_id}: {query.query[:100]}...")
        
        return response
        
    except Exception as e:
        logger.error(f"Error processing medical query: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")

@app.get("/query-history/{query_id}", response_model=QueryResponse)
async def get_query_history(query_id: str):
    """Retrieve a specific query from history"""
    if query_id not in query_history:
        raise HTTPException(status_code=404, detail="Query not found")
    
    return query_history[query_id]

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "timestamp": datetime.now()}

@app.get("/agent-status")
async def get_agent_status():
    """Get agent system status"""
    return {
        "status": "operational",
        "knowledge_base_size": len(knowledge_base.vector_store.index_to_docstore_id) if knowledge_base.vector_store else 0,
        "available_tools": [tool.name for tool in tools],
        "total_queries_processed": len(query_history)
    }

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )