#!/usr/bin/env python3
"""
Enhanced Offline RAG Application with Hybrid Retrieval and LangChain Integration
Combines Ollama with advanced retrieval techniques including BM25, cross-encoder reranking, and conversation memory
"""
import math
from collections import Counter
import os
import sys
import json
import pickle
import sqlite3
import hashlib
import base64
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from pathlib import Path
import fitz  # PyMuPDF
from PIL import Image, ImageTk
import io
import requests
from datetime import datetime
import chromadb
from chromadb.config import Settings
import numpy as np
from typing import List, Dict, Optional, Tuple, Any
import argparse
import subprocess
import shutil
from dataclasses import dataclass, asdict
import logging
from concurrent.futures import ThreadPoolExecutor
import time
from sklearn.metrics.pairwise import cosine_similarity

# LangChain imports
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_community.retrievers import BM25Retriever
from langchain_community.document_transformers import LongContextReorder
from langchain_core.retrievers import BaseRetriever
from langchain.callbacks.manager import CallbackManagerForRetrieverRun
from langchain.llms.base import BaseLLM
from langchain.schema import BaseMessage, HumanMessage, AIMessage
from pydantic import BaseModel, Field

# Try importing CrossEncoder (optional dependency)
try:
    from sentence_transformers import CrossEncoder
    CROSSENCODER_AVAILABLE = True
except ImportError:
    CROSSENCODER_AVAILABLE = False
    CrossEncoder = None
    logger.warning("CrossEncoder not available. Install with: pip install sentence-transformers")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class DocumentChunk:
    """Enhanced document chunk with metadata"""
    text: str
    metadata: Dict
    embedding: Optional[List[float]] = None
    page_image: Optional[str] = None  # Base64 encoded image
    bm25_score: Optional[float] = None
    rerank_score: Optional[float] = None

@dataclass
class ConversationEntry:
    """Conversation history entry"""
    query: str
    response: str
    sources: List[Dict]
    timestamp: str

class OfflineEmbeddings:
    """Enhanced offline embedding using TF-IDF"""
    
    def __init__(self):
        self.vocabulary = {}
        self.idf_scores = {}
        self.is_fitted = False
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        self.fitted_texts = []
    
    def fit(self, texts: List[str]):
        """Fit the embedding model on texts"""
        if not texts:
            logger.warning("No texts provided for fitting embeddings")
            return
        
        # Filter out empty texts
        valid_texts = [text for text in texts if text and text.strip()]
        if not valid_texts:
            logger.warning("No valid texts found")
            return
        
        try:
            self.vectorizer.fit(valid_texts)
            self.fitted_texts = valid_texts
            self.is_fitted = True
            logger.info(f"Fitted embeddings model with {len(valid_texts)} documents")
        except Exception as e:
            logger.error(f"Error fitting embeddings: {e}")
            raise
    
    def embed_text(self, text: str) -> List[float]:
        """Generate embedding for a single text"""
        if not self.is_fitted:
            logger.warning("Embeddings model not fitted yet")
            return [0.0] * 100  # Return default vector
        
        if not text or not text.strip():
            return [0.0] * len(self.vectorizer.get_feature_names_out())
        
        try:
            embedding_matrix = self.vectorizer.transform([text])
            return embedding_matrix.toarray()[0].tolist()
        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            return [0.0] * len(self.vectorizer.get_feature_names_out())
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts"""
        if not texts:
            return []
        return [self.embed_text(text) for text in texts]
    
    def embed_query(self, query: str) -> List[float]:
        """Generate embedding for query (alias for embed_text)"""
        return self.embed_text(query)

class SimpleCrossEncoder:
    """Simple cross-encoder using TF-IDF similarity when sentence-transformers unavailable"""
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words='english')
        self.fitted = False
    
    def predict(self, pairs: List[List[str]]) -> List[float]:
        """Predict similarity scores for query-document pairs"""
        if not pairs:
            return []
        
        queries = [pair[0] for pair in pairs]
        docs = [pair[1] for pair in pairs]
        
        try:
            # Combine all texts to fit vectorizer
            all_texts = list(set(queries + docs))
            if not self.fitted:
                self.vectorizer.fit(all_texts)
                self.fitted = True
            
            # Calculate similarities
            scores = []
            for query, doc in pairs:
                query_vec = self.vectorizer.transform([query])
                doc_vec = self.vectorizer.transform([doc])
                similarity = cosine_similarity(query_vec, doc_vec)[0][0]
                scores.append(float(similarity))
            
            return scores
        except Exception as e:
            logger.error(f"Error in cross-encoder prediction: {e}")
            return [0.5] * len(pairs)  # Return neutral scores

class CrossEncoderReranker:
    """Cross-encoder reranker for document relevance scoring"""
    
    def __init__(self, k=5):
        self.k = k
        if CROSSENCODER_AVAILABLE:
            try:
                self.cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
                logger.info("Using CrossEncoder model")
            except Exception as e:
                logger.warning(f"Could not load CrossEncoder: {e}, using fallback")
                self.cross_encoder = SimpleCrossEncoder()
        else:
            self.cross_encoder = SimpleCrossEncoder()
            logger.info("Using simple TF-IDF cross-encoder")
    
    def rerank(self, query: str, documents: List[Document]) -> List[Document]:
        """Rerank documents based on query relevance"""
        if not documents:
            return []
        
        try:
            pairs = [[query, doc.page_content] for doc in documents]
            scores = self.cross_encoder.predict(pairs)
            
            # Add rerank scores to metadata
            for doc, score in zip(documents, scores):
                doc.metadata['rerank_score'] = float(score)
            
            # Sort by score and return top k
            doc_score_pairs = list(zip(documents, scores))
            reranked_docs = sorted(doc_score_pairs, key=lambda x: x[1], reverse=True)
            
            return [doc for doc, score in reranked_docs[:self.k]]
        except Exception as e:
            logger.error(f"Error in reranking: {e}")
            return documents[:self.k]

class HybridRetriever:
    """Hybrid retriever combining BM25 and vector search with reranking"""
    
    def __init__(self, documents: List[Document], embeddings_model, k=5):
        self.documents = documents
        self.embeddings_model = embeddings_model
        self.k = k
        
        # Initialize BM25 retriever
        self.bm25_retriever = self._create_bm25_retriever(documents)
        
        # Initialize reranker
        self.reranker = CrossEncoderReranker(k=k)
        
        # Generate and store embeddings for vector search
        self.doc_embeddings = self._generate_embeddings(documents)
    
    def _create_bm25_retriever(self, documents: List[Document]):
        """Create BM25 retriever from documents"""
        try:
            # Simple BM25 implementation
            class SimpleBM25:
                def __init__(self, documents):
                    self.documents = documents
                    self.doc_texts = [doc.page_content for doc in documents]
                    self.vectorizer = TfidfVectorizer(analyzer='word', ngram_range=(1, 1), stop_words='english')
                    self.tfidf_matrix = self.vectorizer.fit_transform(self.doc_texts)
                
                def get_relevant_documents(self, query: str, k: int = 10) -> List[Document]:
                    query_vec = self.vectorizer.transform([query])
                    scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
                    
                    # Get top k indices
                    top_indices = np.argsort(scores)[-k:][::-1]
                    
                    # Add BM25 scores to metadata
                    results = []
                    for idx in top_indices:
                        if scores[idx] > 0:  # Only include documents with positive scores
                            doc = Document(
                                page_content=self.documents[idx].page_content,
                                metadata={**self.documents[idx].metadata, 'bm25_score': float(scores[idx])}
                            )
                            results.append(doc)
                    
                    return results
            
            return SimpleBM25(documents)
        except Exception as e:
            logger.error(f"Error creating BM25 retriever: {e}")
            return None
    
    def _generate_embeddings(self, documents: List[Document]) -> List[List[float]]:
        """Generate embeddings for all documents"""
        try:
            texts = [doc.page_content for doc in documents]
            return self.embeddings_model.embed_documents(texts)
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            return []
    
    def get_relevant_documents(self, query: str) -> List[Document]:
        """Get relevant documents using hybrid approach"""
        try:
            # BM25 retrieval
            bm25_docs = []
            if self.bm25_retriever:
                bm25_docs = self.bm25_retriever.get_relevant_documents(query, k=10)
            
            # Vector retrieval
            vector_docs = self._vector_search(query, k=10)
            
            # Combine and deduplicate
            seen_contents = set()
            combined_docs = []
            
            for doc in bm25_docs + vector_docs:
                content_hash = hash(doc.page_content)
                if content_hash not in seen_contents:
                    combined_docs.append(doc)
                    seen_contents.add(content_hash)
            
            # Apply long context reordering
            reordered_docs = self._reorder_documents(combined_docs)
            
            # Rerank using cross-encoder
            return self.reranker.rerank(query, reordered_docs)
            
        except Exception as e:
            logger.error(f"Error in hybrid retrieval: {e}")
            return []
    
    def _vector_search(self, query: str, k: int = 10) -> List[Document]:
        """Perform vector similarity search"""
        try:
            if not self.doc_embeddings:
                return []
            
            query_embedding = self.embeddings_model.embed_query(query)
            similarities = cosine_similarity([query_embedding], self.doc_embeddings)[0]
            
            # Get top k indices
            top_indices = np.argsort(similarities)[-k:][::-1]
            
            results = []
            for idx in top_indices:
                if similarities[idx] > 0:
                    doc = Document(
                        page_content=self.documents[idx].page_content,
                        metadata={**self.documents[idx].metadata, 'vector_score': float(similarities[idx])}
                    )
                    results.append(doc)
            
            return results
        except Exception as e:
            logger.error(f"Error in vector search: {e}")
            return []
    
    def _reorder_documents(self, documents: List[Document]) -> List[Document]:
        """Apply long context reordering"""
        try:
            # Simple reordering: interleave high and low scoring documents
            if len(documents) <= 2:
                return documents
            
            # Sort by combined scores
            scored_docs = []
            for doc in documents:
                bm25_score = doc.metadata.get('bm25_score', 0)
                vector_score = doc.metadata.get('vector_score', 0)
                combined_score = bm25_score * 0.5 + vector_score * 0.5
                scored_docs.append((doc, combined_score))
            
            scored_docs.sort(key=lambda x: x[1], reverse=True)
            
            # Reorder: put highest scoring at beginning and end, lower scores in middle
            reordered = []
            docs_only = [doc for doc, score in scored_docs]
            
            for i in range(len(docs_only)):
                if i % 2 == 0:
                    reordered.append(docs_only[i])
                else:
                    reordered.insert(len(reordered)//2, docs_only[i])
            
            return reordered
        except Exception as e:
            logger.error(f"Error in document reordering: {e}")
            return documents

class ConversationMemory:
    """Simple conversation memory implementation"""
    
    def __init__(self, max_entries: int = 10):
        self.max_entries = max_entries
        self.entries: List[ConversationEntry] = []
    
    def add_entry(self, query: str, response: str, sources: List[Dict]):
        """Add conversation entry"""
        entry = ConversationEntry(
            query=query,
            response=response,
            sources=sources,
            timestamp=datetime.now().isoformat()
        )
        self.entries.append(entry)
        
        # Keep only recent entries
        if len(self.entries) > self.max_entries:
            self.entries = self.entries[-self.max_entries:]
    
    def get_context(self, max_turns: int = 3) -> str:
        """Get recent conversation context"""
        if not self.entries:
            return ""
        
        recent_entries = self.entries[-max_turns:]
        context_parts = []
        
        for entry in recent_entries:
            context_parts.append(f"Human: {entry.query}")
            context_parts.append(f"Assistant: {entry.response}")
        
        return "\n".join(context_parts)
    
    def clear(self):
        """Clear conversation history"""
        self.entries.clear()

class OllamaLangChainLLM(BaseLLM):
    """LangChain-compatible wrapper for Ollama"""
    
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.2:1b"):
        super().__init__()
        self.base_url = base_url
        self.model = model
    
    def _call(self, prompt: str, stop: Optional[List[str]] = None, **kwargs) -> str:
        """Generate response using Ollama"""
        try:
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False
            }
            
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=60
            )
            
            if response.status_code == 200:
                return response.json().get('response', 'No response generated')
            else:
                return f"Error: {response.status_code}"
                
        except Exception as e:
            return f"Error: {str(e)}"
    
    @property
    def _llm_type(self) -> str:
        return "ollama"

class EnhancedKnowledgeBase:
    """Enhanced knowledge base with hybrid retrieval capabilities"""
    
    def __init__(self, data_dir: str = "./knowledge_base"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        # Initialize directories
        (self.data_dir / "documents").mkdir(exist_ok=True)
        (self.data_dir / "images").mkdir(exist_ok=True)
        (self.data_dir / "chunks").mkdir(exist_ok=True)
        
        # Initialize ChromaDB
        self.chroma_client = chromadb.PersistentClient(
            path=str(self.data_dir / "vectorstore"),
            settings=Settings(anonymized_telemetry=False)
        )
        
        try:
            self.collection = self.chroma_client.get_collection("documents")
        except:
            self.collection = self.chroma_client.create_collection("documents")
        
        # Initialize components
        self.embeddings = OfflineEmbeddings()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ".", "!", "?", ";", ",", " "]
        )
        
        # Initialize SQLite
        self.db_path = self.data_dir / "metadata.db"
        self._init_database()
        
        # Load existing model
        self._load_embeddings_model()
        
        # Initialize conversation memory
        self.memory = ConversationMemory()
    
    def _init_database(self):
        """Initialize SQLite database"""
        conn = sqlite3.connect(self.db_path)
                        cursor = conn.cursor()
                cursor.execute("""
                    SELECT c.*, d.filename, d.file_path 
                    FROM chunks c 
                    JOIN documents d ON c.document_id = d.id 
                    WHERE c.text LIKE ? OR c.text LIKE ?
                    ORDER BY c.document_id, c.page_number, c.chunk_index
                """, (f'%{query[:50]}%', f'%{query.lower()[:50]}%'))
                
                chunk_data = cursor.fetchone()
                conn.close()
                
                result = {
                    'text': doc.page_content,
                    'metadata': doc.metadata,
                    'bm25_score': doc.metadata.get('bm25_score', 0),
                    'vector_score': doc.metadata.get('vector_score', 0),
                    'rerank_score': doc.metadata.get('rerank_score', 0),
                    'page_number': doc.metadata.get('page_number', 1),
                    'filename': doc.metadata.get('original_filename', 'Unknown'),
                    'file_path': doc.metadata.get('file_path', ''),
                    'page_image_path': chunk_data[6] if chunk_data else None
                }
                results.append(result)
            
            return results
            
        except Exception as e:
            logger.error(f"Error in hybrid search: {e}")
            return []
    
    def get_stats(self) -> Dict:
        """Get knowledge base statistics"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute("SELECT COUNT(*) FROM documents")
            total_docs = cursor.fetchone()[0]
            
            cursor.execute("SELECT COUNT(*) FROM chunks")
            total_chunks = cursor.fetchone()[0]
            
            cursor.execute("SELECT filename, total_chunks FROM documents")
            docs_info = cursor.fetchall()
            
            conn.close()
            
            return {
                'total_documents': total_docs,
                'total_chunks': total_chunks,
                'documents': docs_info
            }
        except:
            return {'total_documents': 0, 'total_chunks': 0, 'documents': []}
    
    def clear_all(self) -> bool:
        """Clear entire knowledge base"""
        try:
            # Clear ChromaDB
            self.chroma_client.delete_collection("documents")
            self.collection = self.chroma_client.create_collection("documents")
            
            # Clear SQLite
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("DELETE FROM chunks")
            cursor.execute("DELETE FROM documents")
            cursor.execute("DELETE FROM conversation_history")
            conn.commit()
            conn.close()
            
            # Clear files
            for subdir in ["documents", "images", "chunks"]:
                dir_path = self.data_dir / subdir
                if dir_path.exists():
                    shutil.rmtree(dir_path)
                    dir_path.mkdir(exist_ok=True)
            
            # Reset components
            self.embeddings = OfflineEmbeddings()
            self.memory.clear()
            
            logger.info("Knowledge base cleared successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error clearing knowledge base: {e}")
            return False

class EnhancedOllamaClient:
    """Enhanced Ollama client with conversation chain capabilities"""
    
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.2:1b"):
        self.base_url = base_url
        self.model = model
        self.llm = OllamaLangChainLLM(base_url, model)
    
    def is_available(self) -> bool:
        """Check if Ollama is running"""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return response.status_code == 200
        except:
            return False
    
    def list_models(self) -> List[str]:
        """List available models"""
        try:
            response = requests.get(f"{self.base_url}/api/tags")
            if response.status_code == 200:
                data = response.json()
                return [model['name'] for model in data.get('models', [])]
        except:
            pass
        return []
    
    def create_conversation_chain(self, retriever: HybridRetriever, memory: ConversationMemory):
        """Create conversation chain with memory and retrieval"""
        class ConversationalRAGChain:
            def __init__(self, llm, retriever, memory):
                self.llm = llm
                self.retriever = retriever
                self.memory = memory
            
            def invoke(self, query: str) -> Dict[str, Any]:
                """Process query with conversation context"""
                try:
                    # Get conversation context
                    conversation_context = self.memory.get_context(max_turns=3)
                    
                    # Retrieve relevant documents
                    relevant_docs = self.retriever.get_relevant_documents(query)
                    
                    # Prepare context from documents
                    doc_context = "\n\n".join([
                        f"Source: {doc.metadata.get('original_filename', 'Unknown')} "
                        f"(Page {doc.metadata.get('page_number', 'Unknown')})\n{doc.page_content}"
                        for doc in relevant_docs
                    ])
                    
                    # Create comprehensive prompt
                    prompt = f"""Previous conversation:
{conversation_context}

Relevant document context:
{doc_context}

Current question: {query}

Please provide a helpful answer based on the context above. If the context doesn't contain enough information, say so clearly."""
                    
                    # Generate response
                    response = self.llm._call(prompt)
                    
                    # Convert documents to dict format for sources
                    sources = []
                    for doc in relevant_docs:
                        source = {
                            'text': doc.page_content,
                            'metadata': doc.metadata,
                            'filename': doc.metadata.get('original_filename', 'Unknown'),
                            'page_number': doc.metadata.get('page_number', 1),
                            'bm25_score': doc.metadata.get('bm25_score', 0),
                            'vector_score': doc.metadata.get('vector_score', 0),
                            'rerank_score': doc.metadata.get('rerank_score', 0)
                        }
                        sources.append(source)
                    
                    # Add to memory
                    self.memory.add_entry(query, response, sources)
                    
                    return {
                        'answer': response,
                        'source_documents': relevant_docs,
                        'sources': sources
                    }
                    
                except Exception as e:
                    logger.error(f"Error in conversation chain: {e}")
                    return {
                        'answer': f"Error processing query: {str(e)}",
                        'source_documents': [],
                        'sources': []
                    }
        
        return ConversationalRAGChain(self.llm, retriever, memory)

class EnhancedRAGApplication:
    """Enhanced RAG Application with hybrid retrieval and conversation memory"""
    
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Enhanced Offline RAG Application")
        self.root.geometry("1400x900")
        
        # Initialize components
        self.ollama_client = EnhancedOllamaClient()
        self.knowledge_base = EnhancedKnowledgeBase()
        self.conversation_chain = None
        
        # GUI variables
        self.current_query = tk.StringVar()
        self.selected_model = tk.StringVar(value="llama3.2")
        self.chunk_display_count = tk.IntVar(value=5)
        
        # Chat history for display
        self.chat_history = []
        
        self.setup_gui()
        self.check_ollama_status()
        self.initialize_conversation_chain()
    
    def setup_gui(self):
        """Setup the enhanced GUI interface"""
        # Create main frames
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Top frame for controls
        control_frame = ttk.Frame(main_frame)
        control_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Model selection
        ttk.Label(control_frame, text="Ollama Model:").pack(side=tk.LEFT, padx=(0, 5))
        model_combo = ttk.Combobox(control_frame, textvariable=self.selected_model, width=20)
        model_combo.pack(side=tk.LEFT, padx=(0, 10))
        model_combo.bind('<<ComboboxSelected>>', self.on_model_changed)
        
        # Status label
        self.status_label = ttk.Label(control_frame, text="Checking Ollama...", foreground="orange")
        self.status_label.pack(side=tk.LEFT, padx=(10, 0))
        
        # Settings frame
        settings_frame = ttk.Frame(control_frame)
        settings_frame.pack(side=tk.LEFT, padx=(20, 0))
        
        ttk.Label(settings_frame, text="Chunks to show:").pack(side=tk.LEFT, padx=(0, 5))
        chunk_spinner = ttk.Spinbox(settings_frame, from_=1, to=10, textvariable=self.chunk_display_count, width=5)
        chunk_spinner.pack(side=tk.LEFT)
        
        # Buttons frame
        buttons_frame = ttk.Frame(control_frame)
        buttons_frame.pack(side=tk.RIGHT)
        
        ttk.Button(buttons_frame, text="Upload Documents", command=self.upload_documents).pack(side=tk.LEFT, padx=5)
        ttk.Button(buttons_frame, text="KB Stats", command=self.show_stats).pack(side=tk.LEFT, padx=5)
        ttk.Button(buttons_frame, text="Clear Chat", command=self.clear_chat_history).pack(side=tk.LEFT, padx=5)
        ttk.Button(buttons_frame, text="Clear KB", command=self.clear_knowledge_base).pack(side=tk.LEFT, padx=5)
        
        # Create notebook for tabs
        notebook = ttk.Notebook(main_frame)
        notebook.pack(fill=tk.BOTH, expand=True)
        
        # Enhanced Chat tab
        chat_frame = ttk.Frame(notebook)
        notebook.add(chat_frame, text="Enhanced Chat")
        
        # Chat history display
        history_frame = ttk.Frame(chat_frame)
        history_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        ttk.Label(history_frame, text="Conversation History:", font=("Arial", 12, "bold")).pack(anchor=tk.W)
        
        # Chat display with scrollbar
        chat_display_frame = ttk.Frame(history_frame)
        chat_display_frame.pack(fill=tk.BOTH, expand=True)
        
        self.chat_display = scrolledtext.ScrolledText(
            chat_display_frame, 
            wrap=tk.WORD, 
            height=15, 
            font=("Arial", 10),
            state=tk.DISABLED
        )
        self.chat_display.pack(fill=tk.BOTH, expand=True)
        
        # Configure text tags for styling
        self.chat_display.tag_configure("query", foreground="blue", font=("Arial", 10, "bold"))
        self.chat_display.tag_configure("response", foreground="black")
        self.chat_display.tag_configure("sources", foreground="gray", font=("Arial", 9))
        self.chat_display.tag_configure("timestamp", foreground="gray", font=("Arial", 8))
        
        # Query input frame
        query_frame = ttk.Frame(chat_frame)
        query_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(query_frame, text="Ask a question:", font=("Arial", 11)).pack(anchor=tk.W)
        
        input_frame = ttk.Frame(query_frame)
        input_frame.pack(fill=tk.X, pady=(5, 0))
        
        self.query_entry = ttk.Entry(input_frame, textvariable=self.current_query, font=("Arial", 11))
        self.query_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
        self.query_entry.bind('<Return>', lambda e: self.process_enhanced_query())
        
        self.ask_button = ttk.Button(input_frame, text="Ask", command=self.process_enhanced_query)
        self.ask_button.pack(side=tk.RIGHT)
        
        # Sources frame
        sources_frame = ttk.Frame(chat_frame)
        sources_frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Label(sources_frame, text="Retrieved Sources & Scores:", font=("Arial", 11, "bold")).pack(anchor=tk.W)
        
        # Sources treeview
        columns = ("source", "page", "bm25", "vector", "rerank")
        self.sources_tree = ttk.Treeview(sources_frame, columns=columns, show="tree headings", height=8)
        
        self.sources_tree.heading("#0", text="Chunk")
        self.sources_tree.heading("source", text="Source")
        self.sources_tree.heading("page", text="Page")
        self.sources_tree.heading("bm25", text="BM25")
        self.sources_tree.heading("vector", text="Vector")
        self.sources_tree.heading("rerank", text="Rerank")
        
        self.sources_tree.column("#0", width=100)
        self.sources_tree.column("source", width=200)
        self.sources_tree.column("page", width=80)
        self.sources_tree.column("bm25", width=80)
        self.sources_tree.column("vector", width=80)
        self.sources_tree.column("rerank", width=80)
        
        sources_scroll = ttk.Scrollbar(sources_frame, orient=tk.VERTICAL, command=self.sources_tree.yview)
        self.sources_tree.configure(yscrollcommand=sources_scroll.set)
        
        self.sources_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sources_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.sources_tree.bind('<<TreeviewSelect>>', self.show_source_details)
        
        # Document Analysis tab
        analysis_frame = ttk.Frame(notebook)
        notebook.add(analysis_frame, text="Document Analysis")
        
        # Analysis controls
        analysis_control_frame = ttk.Frame(analysis_frame)
        analysis_control_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(analysis_control_frame, text="Analyze Document Chunks:", font=("Arial", 12, "bold")).pack(anchor=tk.W)
        
        # Document selection
        doc_select_frame = ttk.Frame(analysis_control_frame)
        doc_select_frame.pack(fill=tk.X, pady=(5, 0))
        
        ttk.Label(doc_select_frame, text="Select Document:").pack(side=tk.LEFT, padx=(0, 5))
        self.doc_var = tk.StringVar()
        self.doc_combo = ttk.Combobox(doc_select_frame, textvariable=self.doc_var, width=40)
        self.doc_combo.pack(side=tk.LEFT, padx=(0, 10))
        self.doc_combo.bind('<<ComboboxSelected>>', self.load_document_analysis)
        
        # Analysis display
        analysis_paned = ttk.PanedWindow(analysis_frame, orient=tk.HORIZONTAL)
        analysis_paned.pack(fill=tk.BOTH, expand=True)
        
        # Left: Chunk list
        chunk_list_frame = ttk.Frame(analysis_paned)
        analysis_paned.add(chunk_list_frame, weight=1)
        
        ttk.Label(chunk_list_frame, text="Document Chunks:").pack(anchor=tk.W)
        
        chunk_columns = ("chunk", "page", "size", "preview")
        self.chunks_tree = ttk.Treeview(chunk_list_frame, columns=chunk_columns, show="tree headings")
        
        self.chunks_tree.heading("#0", text="ID")
        self.chunks_tree.heading("chunk", text="Chunk #")
        self.chunks_tree.heading("page", text="Page")
        self.chunks_tree.heading("size", text="Size")
        self.chunks_tree.heading("preview", text="Preview")
        
        chunk_scroll = ttk.Scrollbar(chunk_list_frame, orient=tk.VERTICAL, command=self.chunks_tree.yview)
        self.chunks_tree.configure(yscrollcommand=chunk_scroll.set)
        
        self.chunks_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        chunk_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.chunks_tree.bind('<<TreeviewSelect>>', self.show_chunk_details)
        
        # Right: Chunk details
        chunk_detail_frame = ttk.Frame(analysis_paned)
        analysis_paned.add(chunk_detail_frame, weight=2)
        
        # Chunk content
        content_paned = ttk.PanedWindow(chunk_detail_frame, orient=tk.VERTICAL)
        content_paned.pack(fill=tk.BOTH, expand=True)
        
        # Text content
        text_frame = ttk.Frame(content_paned)
        content_paned.add(text_frame, weight=1)
        
        ttk.Label(text_frame, text="Chunk Text:").pack(anchor=tk.W)
        self.chunk_text = scrolledtext.ScrolledText(text_frame, wrap=tk.WORD, height=10)
        self.chunk_text.pack(fill=tk.BOTH, expand=True)
        
        # Image preview
        image_frame = ttk.Frame(content_paned)
        content_paned.add(image_frame, weight=1)
        
        ttk.Label(image_frame, text="Page Preview:").pack(anchor=tk.W)
        self.chunk_image_label = ttk.Label(image_frame, text="No image selected")
        self.chunk_image_label.pack(fill=tk.BOTH, expand=True)
        
        # Progress bar
        self.progress_var = tk.StringVar(value="Ready")
        self.progress_label = ttk.Label(main_frame, textvariable=self.progress_var)
        self.progress_label.pack(pady=(10, 0))
        
        self.progress_bar = ttk.Progressbar(main_frame, mode='indeterminate')
        self.progress_bar.pack(fill=tk.X, pady=(5, 0))
        
        # Load existing data
        self.refresh_document_lists()
    
    def on_model_changed(self, event=None):
        """Handle model selection change"""
        new_model = self.selected_model.get()
        self.ollama_client = EnhancedOllamaClient(model=new_model)
        self.initialize_conversation_chain()
    
    def check_ollama_status(self):
        """Check if Ollama is running and update status"""
        def check():
            if self.ollama_client.is_available():
                models = self.ollama_client.list_models()
                self.root.after(0, lambda: self.update_ollama_status(True, models))
            else:
                self.root.after(0, lambda: self.update_ollama_status(False, []))
        
        threading.Thread(target=check, daemon=True).start()
    
    def update_ollama_status(self, available: bool, models: List[str]):
        """Update Ollama status in GUI"""
        if available:
            self.status_label.config(text="✅ Ollama Connected", foreground="green")
            # Update model combobox
            for widget in self.root.winfo_children():
                if isinstance(widget, ttk.Frame):
                    for child in widget.winfo_children():
                        if isinstance(child, ttk.Frame):
                            for subchild in child.winfo_children():
                                if isinstance(subchild, ttk.Combobox) and subchild['textvariable'] == str(self.selected_model):
                                    subchild['values'] = models
                                    if models and self.selected_model.get() not in models:
                                        self.selected_model.set(models[0])
                                    break
        else:
            self.status_label.config(text="❌ Ollama Not Available", foreground="red")
    
    def initialize_conversation_chain(self):
        """Initialize conversation chain with hybrid retriever"""
        try:
            retriever = self.knowledge_base.create_hybrid_retriever()
            if retriever and self.ollama_client.is_available():
                self.conversation_chain = self.ollama_client.create_conversation_chain(
                    retriever, 
                    self.knowledge_base.memory
                )
                logger.info("Conversation chain initialized")
        except Exception as e:
            logger.error(f"Error initializing conversation chain: {e}")
    
    def upload_documents(self):
        """Handle document upload with enhanced processing"""
        file_paths = filedialog.askopenfilenames(
            title="Select Documents",
            filetypes=[
                ("PDF files", "*.pdf"),
                ("Text files", "*.txt"),
                ("Word documents", "*.docx"),
                ("All files", "*.*")
            ]
        )
        
        if file_paths:
            self.process_documents_async(file_paths)
    
    def process_documents_async(self, file_paths: List[str]):
        """Process documents in background thread with enhanced features"""
        def process():
            self.root.after(0, lambda: self.progress_bar.start())
            
            success_count = 0
            for i, file_path in enumerate(file_paths):
                progress_msg = f"Processing {Path(file_path).name} ({i+1}/{len(file_paths)})..."
                self.root.after(0, lambda msg=progress_msg: self.progress_var.set(msg))
                
                success = self.knowledge_base.add_document(
                    file_path, 
                    progress_callback=lambda msg: self.root.after(0, lambda m=msg: self.progress_var.set(m))
                )
                
                if success:
                    success_count += 1
                else:
                    self.root.after(0, lambda: messagebox.showerror("Error", f"Failed to process {Path(file_path).name}"))
            
            # Reinitialize conversation chain with new documents
            self.root.after(0, self.initialize_conversation_chain)
            
            self.root.after(0, lambda: self.progress_bar.stop())
            self.root.after(0, lambda: self.progress_var.set("Ready"))
            self.root.after(0, self.refresh_document_lists)
            
            if success_count > 0:
                self.root.after(0, lambda: messagebox.showinfo("Success", f"Successfully processed {success_count}/{len(file_paths)} document(s)!"))
        
        threading.Thread(target=process, daemon=True).start()
    
    def process_enhanced_query(self):
        """Process user query using enhanced conversation chain"""
        query = self.current_query.get().strip()
        if not query:
            return
        
        if not self.ollama_client.is_available():
            messagebox.showerror("Error", "Ollama is not available. Please start Ollama first.")
            return
        
        if not self.conversation_chain:
            messagebox.showwarning("Warning", "No conversation chain available. Please upload documents first.")
            return
        
        def process():
            self.root.after(0, lambda: self.progress_bar.start())
            self.root.after(0, lambda: self.progress_var.set("Processing query with hybrid retrieval..."))
            
            try:
                # Use conversation chain
                result = self.conversation_chain.invoke(query)
                
                response = result.get('answer', 'No response generated')
                sources = result.get('sources', [])
                source_docs = result.get('source_documents', [])
                
                # Display in chat history
                self.root.after(0, lambda: self.display_enhanced_response(query, response, sources, source_docs))
                
            except Exception as e:
                error_msg = f"Error processing query: {str(e)}"
                self.root.after(0, lambda: self.display_enhanced_response(query, error_msg, [], []))
            
            self.root.after(0, lambda: self.progress_bar.stop())
            self.root.after(0, lambda: self.progress_var.set("Ready"))
        
        threading.Thread(target=process, daemon=True).start()
    
    def display_enhanced_response(self, query: str, response: str, sources: List[Dict], source_docs: List[Document]):
        """Display response with enhanced formatting and source analysis"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        
        # Add to chat history
        entry = {
            'query': query,
            'response': response,
            'sources': sources,
            'timestamp': timestamp
        }
        self.chat_history.append(entry)
        
        # Display in chat window
        self.chat_display.config(state=tk.NORMAL)
        
        # Add timestamp
        self.chat_display.insert(tk.END, f"[{timestamp}] ", "timestamp")
        
        # Add query
        self.chat_display.insert(tk.END, f"Q: {query}\n", "query")
        
        # Add response
        self.chat_display.insert(tk.END, f"A: {response}\n\n", "response")
        
        # Add source summary
        if sources:
            avg_rerank = sum(s.get('rerank_score', 0) for s in sources) / len(sources)
            self.chat_display.insert(tk.END, f"Sources used: {len(sources)} chunks, Avg relevance: {avg_rerank:.3f}\n", "sources")
        
        self.chat_display.insert(tk.END, "="*80 + "\n\n", "sources")
        self.chat_display.config(state=tk.DISABLED)
        self.chat_display.see(tk.END)
        
        # Update sources tree
        self.sources_tree.delete(*self.sources_tree.get_children())
        
        for i, source in enumerate(sources):
            bm25_score = source.get('bm25_score', 0)
            vector_score = source.get('vector_score', 0)
            rerank_score = source.get('rerank_score', 0)
            
            self.sources_tree.insert(
                "", tk.END,
                text=f"Chunk {i+1}",
                values=(
                    source.get('filename', 'Unknown')[:30],
                    source.get('page_number', 'N/A'),
                    f"{bm25_score:.3f}",
                    f"{vector_score:.3f}",
                    f"{rerank_score:.3f}"
                )
            )
        
        # Store current sources for detail view
        self.current_sources = sources
        
        # Clear query
        self.current_query.set("")
    
    def show_source_details(self, event):
        """Show detailed source information"""
        selection = self.sources_tree.selection()
        if not selection or not hasattr(self, 'current_sources'):
            return
        
        item = self.sources_tree.item(selection[0])
        chunk_text = item['text']
        chunk_num = int(chunk_text.split()[-1]) - 1
        
        if chunk_num >= len(self.current_sources):
            return
        
        source = self.current_sources[chunk_num]
        
        # Create enhanced popup window
        detail_window = tk.Toplevel(self.root)
        detail_window.title(f"Source Analysis: {source.get('filename', 'Unknown')}")
        detail_window.geometry("1000x700")
        
        main_detail_frame = ttk.Frame(detail_window)
        main_detail_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Source info with scores
        info_frame = ttk.Frame(main_detail_frame)
        info_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(info_frame, text=f"File: {source.get('filename', 'Unknown')}", font=("Arial", 12, "bold")).pack(anchor=tk.W)
        ttk.Label(info_frame, text=f"Page: {source.get('page_number', 'N/A')}", font=("Arial", 10)).pack(anchor=tk.W)
        
        # Score display
        scores_frame = ttk.Frame(info_frame)
        scores_frame.pack(fill=tk.X, pady=(5, 0))
        
        ttk.Label(scores_frame, text=f"BM25 Score: {source.get('bm25_score', 0):.4f}", foreground="blue").pack(side=tk.LEFT, padx=(0, 20))
        ttk.Label(scores_frame, text=f"Vector Score: {source.get('vector_score', 0):.4f}", foreground="green").pack(side=tk.LEFT, padx=(0, 20))
        ttk.Label(scores_frame, text=f"Rerank Score: {source.get('rerank_score', 0):.4f}", foreground="red").pack(side=tk.LEFT)
        
        # Content display
        content_paned = ttk.PanedWindow(main_detail_frame, orient=tk.HORIZONTAL)
        content_paned.pack(fill=tk.BOTH, expand=True)
        
        # Text content
        text_frame = ttk.Frame(content_paned)
        content_paned.add(text_frame, weight=1)
        
        ttk.Label(text_frame, text="Chunk Text:").pack(anchor=tk.W)
        text_widget = scrolledtext.ScrolledText(text_frame, wrap=tk.WORD, height=20)
        text_widget.pack(fill=tk.BOTH, expand=True)
        text_widget.insert(tk.END, source.get('text', 'No text available'))
        text_widget.config(state=tk.DISABLED)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                filename TEXT,
                file_path TEXT,
                upload_date TEXT,
                file_hash TEXT,
                total_pages INTEGER,
                total_chunks INTEGER
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY,
                document_id TEXT,
                chunk_index INTEGER,
                page_number INTEGER,
                text TEXT,
                chunk_size INTEGER,
                page_image_path TEXT,
                bm25_score REAL,
                rerank_score REAL,
                FOREIGN KEY (document_id) REFERENCES documents (id)
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS conversation_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query TEXT,
                response TEXT,
                sources TEXT,
                timestamp TEXT
            )
        """)
        
        conn.commit()
        conn.close()
    
    def _load_embeddings_model(self):
        """Load embeddings model from disk if exists"""
        embeddings_path = self.data_dir / "embeddings_model.pkl"
        if embeddings_path.exists():
            try:
                with open(embeddings_path, 'rb') as f:
                    self.embeddings = pickle.load(f)
                logger.info("Loaded existing embeddings model")
            except Exception as e:
                logger.warning(f"Could not load embeddings model: {e}")
                self.embeddings = OfflineEmbeddings()
    
    def _save_embeddings_model(self):
        """Save embeddings model to disk"""
        embeddings_path = self.data_dir / "embeddings_model.pkl"
        with open(embeddings_path, 'wb') as f:
            pickle.dump(self.embeddings, f)
    
    def _calculate_file_hash(self, file_path: str) -> str:
        """Calculate file hash for duplicate detection"""
        hasher = hashlib.md5()
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hasher.update(chunk)
        return hasher.hexdigest()
    
    def _extract_text_and_images_from_pdf(self, pdf_path: str) -> List[Tuple[str, str, int]]:
        """Extract text and page images from PDF using RecursiveCharacterTextSplitter"""
        doc = fitz.open(pdf_path)
        pages_data = []
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            
            # Extract text
            text = page.get_text()
            
            # Extract page image
            pix = page.get_pixmap()
            img_data = pix.tobytes("png")
            img_base64 = base64.b64encode(img_data).decode()
            
            pages_data.append((text, img_base64, page_num + 1))
        
        doc.close()
        return pages_data
    
    def add_document(self, file_path: str, progress_callback=None) -> bool:
        """Add document to knowledge base with enhanced processing"""
        try:
            file_path = Path(file_path)
            if not file_path.exists():
                logger.error(f"File does not exist: {file_path}")
                return False
            
            # Calculate file hash
            file_hash = self._calculate_file_hash(file_path)
            
            # Check if document already exists
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT id FROM documents WHERE file_hash = ?", (file_hash,))
            if cursor.fetchone():
                conn.close()
                logger.info(f"Document {file_path.name} already exists in knowledge base")
                return True
            
            # Copy file to documents directory
            doc_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{file_path.stem}"
            dest_path = self.data_dir / "documents" / f"{doc_id}{file_path.suffix}"
            shutil.copy2(file_path, dest_path)
            
            if progress_callback:
                progress_callback("Extracting text and images...")
            
            # Process PDF
            if file_path.suffix.lower() == '.pdf':
                try:
                    pages_data = self._extract_text_and_images_from_pdf(dest_path)
                except Exception as e:
                    logger.error(f"Error processing PDF: {e}")
                    return False
            else:
                # For other file types
                try:
                    with open(dest_path, 'r', encoding='utf-8') as f:
                        text = f.read()
                    pages_data = [(text, None, 1)]
                except Exception as e:
                    logger.error(f"Error reading text file: {e}")
                    return False
            
            if progress_callback:
                progress_callback("Creating chunks with RecursiveCharacterTextSplitter...")
            
            # Create enhanced chunks using RecursiveCharacterTextSplitter
            chunks = []
            all_texts = []
            
            for page_text, page_image, page_num in pages_data:
                if not page_text or not page_text.strip():
                    continue
                
                # Use RecursiveCharacterTextSplitter
                text_chunks = self.text_splitter.split_text(page_text)
                
                for chunk_idx, chunk_text in enumerate(text_chunks):
                    if len(chunk_text.strip()) < 50:  # Skip very small chunks
                        continue
                    
                    chunk_id = f"{doc_id}_page{page_num}_chunk{len(chunks)}"
                    
                    # Save page image if available
                    image_path = None
                    if page_image:
                        try:
                            image_path = self.data_dir / "images" / f"{chunk_id}.png"
                            with open(image_path, 'wb') as f:
                                f.write(base64.b64decode(page_image))
                        except Exception as e:
                            logger.warning(f"Could not save image: {e}")
                    
                    chunk = DocumentChunk(
                        text=chunk_text,
                        metadata={
                            'document_id': doc_id,
                            'filename': file_path.name,
                            'page_number': page_num,
                            'chunk_index': chunk_idx,
                            'file_path': str(dest_path),
                            'original_filename': file_path.name,
                            'unique_doc_id': f"{file_path.name}_{page_num}",
                            'total_chunks_in_page': len(text_chunks),
                            'chunk_size': len(chunk_text)
                        },
                        page_image=page_image
                    )
                    
                    chunks.append(chunk)
                    all_texts.append(chunk_text)
            
            if not chunks:
                logger.error("No valid chunks created")
                return False
            
            if progress_callback:
                progress_callback("Generating embeddings...")
            
            # Fit embeddings model
            existing_texts = self._get_all_texts()
            all_corpus_texts = existing_texts + all_texts
            
            if all_corpus_texts:
                try:
                    self.embeddings.fit(all_corpus_texts)
                    self._save_embeddings_model()
                except Exception as e:
                    logger.error(f"Error fitting embeddings: {e}")
                    return False
            
            # Generate embeddings
            try:
                embeddings = self.embeddings.embed_documents(all_texts)
                if len(embeddings) != len(chunks):
                    logger.error("Embedding count mismatch")
                    return False
            except Exception as e:
                logger.error(f"Error generating embeddings: {e}")
                return False
            
            if progress_callback:
                progress_callback("Saving to vector store...")
            
            # Add to ChromaDB
            try:
                chunk_ids = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]
                self.collection.add(
                    ids=chunk_ids,
                    documents=all_texts,
                    embeddings=embeddings,
                    metadatas=[chunk.metadata for chunk in chunks]
                )
            except Exception as e:
                logger.error(f"Error adding to ChromaDB: {e}")
                return False
            
            if progress_callback:
                progress_callback("Saving to database...")
            
            # Save to SQLite
            try:
                cursor.execute("""
                    INSERT INTO documents (id, filename, file_path, upload_date, file_hash, total_pages, total_chunks)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (doc_id, file_path.name, str(dest_path), datetime.now().isoformat(), 
                      file_hash, len(pages_data), len(chunks)))
                
                for chunk in chunks:
                    image_path_str = None
                    if chunk.page_image:
                        image_path_str = str(self.data_dir / "images" / f"{doc_id}_page{chunk.metadata['page_number']}_chunk{chunk.metadata['chunk_index']}.png")
                    
                    cursor.execute("""
                        INSERT INTO chunks (id, document_id, chunk_index, page_number, text, chunk_size, page_image_path, bm25_score, rerank_score)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (f"{doc_id}_chunk_{chunk.metadata['chunk_index']}", doc_id, 
                          chunk.metadata['chunk_index'], chunk.metadata['page_number'],
                          chunk.text, len(chunk.text), image_path_str, 0.0, 0.0))
                
                conn.commit()
                conn.close()
                
                logger.info(f"Successfully added document: {file_path.name} ({len(chunks)} chunks)")
                return True
                
            except Exception as e:
                logger.error(f"Error saving to database: {e}")
                conn.close()
                return False
            
        except Exception as e:
            logger.error(f"Error adding document: {e}")
            return False
    
    def _get_all_texts(self) -> List[str]:
        """Get all existing texts from database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT text FROM chunks WHERE text IS NOT NULL AND text != ''")
            texts = [row[0] for row in cursor.fetchall() if row[0] and row[0].strip()]
            conn.close()
            return texts
        except Exception as e:
            logger.error(f"Error getting texts: {e}")
            return []
    
    def create_hybrid_retriever(self) -> Optional[HybridRetriever]:
        """Create hybrid retriever from stored documents"""
        try:
            # Get all documents from database
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("""
                SELECT c.text, c.document_id, c.page_number, c.chunk_index, d.filename
                FROM chunks c
                JOIN documents d ON c.document_id = d.id
            """)
            
            rows = cursor.fetchall()
            conn.close()
            
            if not rows:
                return None
            
            # Convert to LangChain documents
            documents = []
            for text, doc_id, page_num, chunk_idx, filename in rows:
                doc = Document(
                    page_content=text,
                    metadata={
                        'document_id': doc_id,
                        'original_filename': filename,
                        'page_number': page_num,
                        'chunk_index': chunk_idx,
                        'unique_doc_id': f"{filename}_{page_num}",
                        'chunk_size': len(text)
                    }
                )
                documents.append(doc)
            
            if not documents:
                return None
            
            # Create hybrid retriever
            return HybridRetriever(documents, self.embeddings, k=5)
            
        except Exception as e:
            logger.error(f"Error creating hybrid retriever: {e}")
            return None
    
    def search_with_hybrid_retrieval(self, query: str, k: int = 5) -> List[Dict]:
        """Search using hybrid retrieval approach"""
        try:
            retriever = self.create_hybrid_retriever()
            if not retriever:
                return []
            
            # Get relevant documents
            relevant_docs = retriever.get_relevant_documents(query)
            
            # Convert to search results format
            results = []
            for doc in relevant_docs:
                # Get additional metadata from database
                conn = sqlite3.connect(self.db_path)
                cursor