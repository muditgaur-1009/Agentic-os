
import os
from typing import Dict, List, Any, TypedDict, Annotated
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolExecutor
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextFileLoader
from langchain.tools import BaseTool
from langchain.schema import Document
from langchain_core.messages import HumanMessage, SystemMessage
import operator

# State definition for the graph
class AgentState(TypedDict):
    messages: Annotated[List, operator.add]
    user_query: str
    relevant_verses: List[str]
    context: str
    advice: str
    next_action: str

class GitaRAGAgent:
    def __init__(self, openai_api_key: str, gita_text_path: str = None):
        """
        Initialize the Bhagavad Gita RAG Agent
        
        Args:
            openai_api_key: OpenAI API key
            gita_text_path: Path to Bhagavad Gita text file (optional)
        """
        self.llm = ChatOpenAI(
            api_key=openai_api_key,
            model="gpt-4-turbo-preview",
            temperature=0.3
        )
        
        self.embeddings = OpenAIEmbeddings(api_key=openai_api_key)
        
        # Initialize vector store
        self.vector_store = self._setup_vector_store(gita_text_path)
        
        # Create the graph
        self.graph = self._create_graph()

    def _setup_vector_store(self, gita_text_path: str = None):
        """Setup vector store with Bhagavad Gita content"""
        if gita_text_path and os.path.exists(gita_text_path):
            # Load from file if provided
            loader = TextFileLoader(gita_text_path)
            documents = loader.load()
        else:
            # Use sample verses if no file provided
            documents = self._get_sample_gita_content()
        
        # Split text into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", ".", "।"]
        )
        
        splits = text_splitter.split_documents(documents)
        
        # Create vector store
        vector_store = FAISS.from_documents(splits, self.embeddings)
        return vector_store

    def _get_sample_gita_content(self):
        """Sample Bhagavad Gita verses for demonstration"""
        sample_verses = [
            {
                "chapter": 2, "verse": 47,
                "sanskrit": "कर्मण्येवाधिकारस्ते मा फलेषु कदाचन।",
                "translation": "You have a right to perform your prescribed duty, but not to the fruits of action.",
                "meaning": "Focus on action without attachment to results. This teaches about duty and detachment."
            },
            {
                "chapter": 2, "verse": 62,
                "sanskrit": "ध्यायतो विषयान्पुंसः सङ्गस्तेषूपजायते।",
                "translation": "While contemplating objects of the senses, attachment for them arises in man.",
                "meaning": "Explains how desire and attachment develop, leading to suffering."
            },
            {
                "chapter": 6, "verse": 5,
                "sanskrit": "उद्धरेदात्मनात्मानं नात्मानमवसादयेत्।",
                "translation": "One must elevate, not degrade, oneself by one's own mind.",
                "meaning": "Self-improvement and self-responsibility are key to spiritual growth."
            },
            {
                "chapter": 18, "verse": 66,
                "sanskrit": "सर्वधर्मान्परित्यज्य मामेकं शरणं व्रज।",
                "translation": "Abandon all varieties of dharma and surrender unto Me alone.",
                "meaning": "Ultimate surrender and devotion lead to liberation from all suffering."
            }
        ]
        
        documents = []
        for verse in sample_verses:
            content = f"Chapter {verse['chapter']}, Verse {verse['verse']}\n"
            content += f"Sanskrit: {verse['sanskrit']}\n"
            content += f"Translation: {verse['translation']}\n"
            content += f"Meaning: {verse['meaning']}"
            
            documents.append(Document(
                page_content=content,
                metadata={
                    "chapter": verse["chapter"],
                    "verse": verse["verse"],
                    "type": "gita_verse"
                }
            ))
        
        return documents

    def _create_graph(self):
        """Create the LangGraph workflow"""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("analyze_query", self.analyze_query)
        workflow.add_node("retrieve_context", self.retrieve_context)
        workflow.add_node("generate_advice", self.generate_advice)
        workflow.add_node("format_response", self.format_response)
        
        # Add edges
        workflow.set_entry_point("analyze_query")
        workflow.add_edge("analyze_query", "retrieve_context")
        workflow.add_edge("retrieve_context", "generate_advice")
        workflow.add_edge("generate_advice", "format_response")
        workflow.add_edge("format_response", END)
        
        return workflow.compile()

    def analyze_query(self, state: AgentState) -> Dict:
        """Analyze the user's query to understand their situation"""
        system_prompt = """You are an expert analyst of human situations and problems. 
        Analyze the user's query to understand:
        1. What kind of problem or situation they're facing
        2. What emotional state they might be in
        3. What type of guidance from Bhagavad Gita would be most relevant
        
        Categories of problems that Gita addresses:
        - Duty and dharma conflicts
        - Anxiety and fear
        - Attachment and desire
        - Purpose and meaning of life
        - Relationships and social obligations
        - Spiritual growth and self-realization
        - Decision making and moral dilemmas
        """
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Analyze this situation: {state['user_query']}")
        ]
        
        response = self.llm.invoke(messages)
        
        return {
            "context": response.content,
            "next_action": "retrieve"
        }

    def retrieve_context(self, state: AgentState) -> Dict:
        """Retrieve relevant verses from Bhagavad Gita"""
        # Search for relevant content
        search_query = state['user_query'] + " " + state.get('context', '')
        relevant_docs = self.vector_store.similarity_search(
            search_query, 
            k=3
        )
        
        relevant_verses = [doc.page_content for doc in relevant_docs]
        
        return {
            "relevant_verses": relevant_verses,
            "next_action": "generate"
        }

    def generate_advice(self, state: AgentState) -> Dict:
        """Generate advice based on Gita teachings"""
        
        gita_expert_prompt = """You are a wise and compassionate spiritual teacher, deeply versed in the Bhagavad Gita. 
        You have spent decades studying and contemplating its teachings, and you understand how to apply ancient wisdom to modern problems.

        Your characteristics:
        - Speak with warmth, compassion, and understanding
        - Draw directly from Gita's teachings but explain them in relatable terms
        - Acknowledge the person's struggle with empathy
        - Provide practical guidance along with spiritual wisdom
        - Use gentle, encouraging tone while being profound
        - Sometimes reference Lord Krishna's counsel to Arjuna
        - Help people see their situation from a higher perspective

        When giving advice:
        1. Acknowledge their situation with compassion
        2. Share relevant Gita wisdom that applies to their problem
        3. Explain how this teaching can help them practically
        4. Provide actionable steps they can take
        5. End with encouragement and hope

        Remember: The Gita teaches us about dharma (righteous duty), karma (action without attachment), bhakti (devotion), and moksha (liberation). Apply these concepts appropriately to help the person.
        """
        
        context_text = "\n".join(state.get('relevant_verses', []))
        
        advice_prompt = f"""
        A person has come to you seeking guidance about this situation:
        {state['user_query']}

        Here are relevant teachings from the Bhagavad Gita:
        {context_text}

        Please provide compassionate, wise counsel based on these teachings. Help them understand how the Gita's wisdom applies to their specific situation.
        """
        
        messages = [
            SystemMessage(content=gita_expert_prompt),
            HumanMessage(content=advice_prompt)
        ]
        
        response = self.llm.invoke(messages)
        
        return {
            "advice": response.content,
            "next_action": "format"
        }

    def format_response(self, state: AgentState) -> Dict:
        """Format the final response"""
        formatted_response = f"""
🕉️ **Guidance from the Bhagavad Gita** 🕉️

{state['advice']}

📚 **Relevant Teachings Referenced:**
{chr(10).join(f"• {verse[:100]}..." for verse in state.get('relevant_verses', [])[:2])}

🙏 May this wisdom bring you peace and clarity on your path.
        """
        
        return {
            "messages": [HumanMessage(content=formatted_response)],
            "next_action": "complete"
        }

    def get_advice(self, user_query: str) -> str:
        """Get advice for a user's situation"""
        initial_state = {
            "messages": [],
            "user_query": user_query,
            "relevant_verses": [],
            "context": "",
            "advice": "",
            "next_action": "start"
        }
        
        result = self.graph.invoke(initial_state)
        
        # Return the formatted response
        if result["messages"]:
            return result["messages"][-1].content
        else:
            return result.get("advice", "I apologize, but I couldn't generate advice at this time.")

# Usage Example
def main():
    """Example usage of the Gita RAG Agent"""
    
    # Initialize the agent (you'll need to provide your OpenAI API key)
    api_key = "your-openai-api-key-here"  # Replace with actual key
    
    try:
        agent = GitaRAGAgent(api_key)
        
        # Example queries
        example_queries = [
            "I'm facing a difficult decision at work where I might have to fire someone I consider a friend. I'm torn between my duty as a manager and my personal relationships.",
            
            "I've been working very hard on a project but I'm not seeing the results I expected. I'm getting frustrated and losing motivation.",
            
            "I'm dealing with a lot of anxiety about the future. I can't stop worrying about things that are out of my control.",
            
            "I feel like I'm losing my sense of purpose in life. Everything feels meaningless and I don't know what I should be doing."
        ]
        
        print("🕉️ Welcome to the Bhagavad Gita Wisdom Agent 🕉️")
        print("Ask me about any life situation, and I'll provide guidance based on the eternal wisdom of the Gita.\n")
        
        # Process example queries
        for i, query in enumerate(example_queries, 1):
            print(f"\n{'='*60}")
            print(f"EXAMPLE {i}: {query}")
            print(f"{'='*60}")
            
            advice = agent.get_advice(query)
            print(advice)
            print("\n" + "-"*60)
        
        # Interactive mode
        print("\n\n🎯 Now you can ask your own questions!")
        while True:
            user_input = input("\nYour situation (or 'quit' to exit): ").strip()
            if user_input.lower() in ['quit', 'exit', 'q']:
                break
            
            if user_input:
                advice = agent.get_advice(user_input)
                print(f"\n{advice}")
    
    except Exception as e:
        print(f"Error: {e}")
        print("\nTo use this agent, you need to:")
        print("1. Install required packages: pip install langgraph langchain-openai langchain-community faiss-cpu")
        print("2. Set your OpenAI API key")
        print("3. Optionally provide a Bhagavad Gita text file")

if __name__ == "__main__":
    main()

# Additional utility functions

class GitaVerse:
    """Utility class for handling Gita verses"""
    
    @staticmethod
    def format_verse(chapter: int, verse: int, sanskrit: str, translation: str, meaning: str) -> str:
        return f"""
Chapter {chapter}, Verse {verse}

Sanskrit: {sanskrit}
Translation: {translation}
Meaning: {meaning}
"""

    @staticmethod
    def create_verse_document(chapter: int, verse: int, sanskrit: str, translation: str, meaning: str) -> Document:
        content = GitaVerse.format_verse(chapter, verse, sanskrit, translation, meaning)
        return Document(
            page_content=content,
            metadata={
                "chapter": chapter,
                "verse": verse,
                "type": "gita_verse",
                "sanskrit": sanskrit
            }
        )

# Configuration class
class GitaAgentConfig:
    """Configuration for the Gita Agent"""
    
    DEFAULT_TEMPERATURE = 0.3
    DEFAULT_MODEL = "gpt-4-turbo-preview"
    DEFAULT_CHUNK_SIZE = 500
    DEFAULT_CHUNK_OVERLAP = 50
    DEFAULT_RETRIEVAL_K = 3
    
    EXPERT_PERSONA = """You are Acharya Vidyananda, a revered spiritual teacher who has dedicated their life to understanding and teaching the Bhagavad Gita. You possess:

    - Deep scholarly knowledge of Sanskrit and the original texts
    - 40+ years of experience counseling people using Gita's wisdom
    - The ability to relate ancient teachings to modern problems
    - A compassionate heart that truly understands human suffering
    - Practical wisdom that helps people take concrete steps forward

    Your approach is:
    - Warm and empathetic, never preachy or judgmental
    - Grounded in authentic Gita teachings, not generic spirituality
    - Focused on practical application, not just theory
    - Respectful of the person's current situation and beliefs
    - Encouraging and hope-inspiring, even in difficult circumstances

    You often reference specific verses, explain their context, and show how they apply to the person's unique situation."""

# Installation and setup instructions
"""
SETUP INSTRUCTIONS:

1. Install required packages:
   pip install langgraph langchain-openai langchain-community faiss-cpu

2. Set your OpenAI API key:
   export OPENAI_API_KEY="your-api-key-here"
   
   Or pass it directly to the GitaRAGAgent constructor.

3. Optional - Prepare Bhagavad Gita text file:
   - Download a complete Bhagavad Gita text file
   - Format it with clear chapter/verse divisions
   - Pass the file path to the agent initialization

4. Usage:
   agent = GitaRAGAgent(api_key="your-key")
   advice = agent.get_advice("Your life situation here")
   print(advice)

FEATURES:
- Intelligent query analysis to understand the user's situation
- Semantic search through Gita teachings for relevant wisdom
- Expert persona that provides compassionate, practical guidance
- Contextual advice that connects ancient wisdom to modern problems
- Formatted responses with relevant verse references

EXAMPLE SITUATIONS IT HANDLES WELL:
- Career and work dilemmas
- Relationship conflicts
- Anxiety and stress management
- Purpose and meaning questions
- Moral and ethical decisions
- Personal growth challenges
- Spiritual seeking and questions
"""