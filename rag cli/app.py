#!/usr/bin/env python3
"""
Enhanced Offline RAG Agent with Ollama, BM25, and Reranking
A CLI-based agentic RAG system with hybrid retrieval and reranking
"""

import os
import sys
import argparse
import json
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import hashlib
import pickle
from datetime import datetime
import io
import base64
import tempfile
import shutil
import time
import stat
import numpy as np
from dataclasses import dataclass, asdict
from pydantic import BaseModel, Field

# PDF and document processing
from PyPDF2 import PdfReader, PdfWriter
import fitz  # PyMuPDF for better text extraction
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from langchain.document_loaders import (
    TextLoader, 
    DirectoryLoader,
    UnstructuredMarkdownLoader
)

# Core libraries
import chromadb
from chromadb.config import Settings
import ollama

# LangChain imports
from langchain.schema import Document
from langchain.embeddings.base import Embeddings
from langchain.vectorstores import Chroma
from langchain.llms.base import LLM
from langchain.agents import Tool, AgentExecutor, create_react_agent
from langchain.prompts import PromptTemplate
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import Chroma
from langchain_core.retrievers import BaseRetriever
from langchain.callbacks.manager import CallbackManagerForRetrieverRun
from langchain_community.document_transformers import LongContextReorder

# Reranking
from sentence_transformers import CrossEncoder
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class DocumentChunk:
    """Enhanced document chunk with metadata"""
    content: str
    source_file: str
    page_number: int
    chunk_index: int
    file_hash: str
    added_date: str
    chunk_type: str = "text"  # text, table, image_caption, etc.
    
    def to_langchain_doc(self) -> Document:
        """Convert to LangChain Document"""
        return Document(
            page_content=self.content,
            metadata=asdict(self)
        )


class OllamaEmbeddings(Embeddings):
    """Custom Ollama embeddings wrapper"""
    
    def __init__(self, model: str = "nomic-embed-text"):
        self.model = model
        
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        embeddings = []
        for text in texts:
            try:
                response = ollama.embeddings(model=self.model, prompt=text)
                embeddings.append(response['embedding'])
            except Exception as e:
                print(f"Error embedding text: {e}")
                # Fallback to zero vector
                embeddings.append([0.0] * 384)  # Adjust dimension as needed
        return embeddings
    
    def embed_query(self, text: str) -> List[float]:
        try:
            response = ollama.embeddings(model=self.model, prompt=text)
            return response['embedding']
        except Exception as e:
            print(f"Error embedding query: {e}")
            return [0.0] * 384  # Fallback


class OllamaLLM(LLM):
    """Custom Ollama LLM wrapper"""
    
    def __init__(self, model: str = "llama3.1"):
        self.model = model
    
    def _call(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        try:
            response = ollama.generate(model=self.model, prompt=prompt)
            return response['response']
        except Exception as e:
            return f"Error generating response: {str(e)}"
    
    @property
    def _llm_type(self) -> str:
        return "ollama"


class EnhancedPDFLoader:
    """Enhanced PDF loader with PyPDF2 and PyMuPDF"""
    
    def __init__(self, file_path: str):
        self.file_path = Path(file_path)
        
    def load(self) -> List[DocumentChunk]:
        """Load PDF with enhanced metadata including page numbers"""
        chunks = []
        file_hash = self._get_file_hash()
        
        try:
            # Use PyMuPDF (fitz) for better text extraction
            doc = fitz.open(str(self.file_path))
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                text = page.get_text()
                
                if text.strip():  # Only process pages with text
                    chunk = DocumentChunk(
                        content=text.strip(),
                        source_file=str(self.file_path),
                        page_number=page_num + 1,  # 1-indexed
                        chunk_index=page_num,
                        file_hash=file_hash,
                        added_date=datetime.now().isoformat(),
                        chunk_type="page"
                    )
                    chunks.append(chunk)
                    
            doc.close()
            
            # Fallback to PyPDF2 if PyMuPDF fails
            if not chunks:
                chunks = self._load_with_pypdf2(file_hash)
                
        except Exception as e:
            print(f"Error with PyMuPDF, trying PyPDF2: {e}")
            chunks = self._load_with_pypdf2(file_hash)
            
        return chunks
    
    def _load_with_pypdf2(self, file_hash: str) -> List[DocumentChunk]:
        """Fallback PDF loading with PyPDF2"""
        chunks = []
        
        try:
            with open(self.file_path, 'rb') as file:
                pdf_reader = PdfReader(file)
                
                for page_num, page in enumerate(pdf_reader.pages):
                    text = page.extract_text()
                    
                    if text.strip():
                        chunk = DocumentChunk(
                            content=text.strip(),
                            source_file=str(self.file_path),
                            page_number=page_num + 1,
                            chunk_index=page_num,
                            file_hash=file_hash,
                            added_date=datetime.now().isoformat(),
                            chunk_type="page"
                        )
                        chunks.append(chunk)
                        
        except Exception as e:
            print(f"Error loading PDF with PyPDF2: {e}")
            
        return chunks
    
    def _get_file_hash(self) -> str:
        """Get SHA-256 hash of file"""
        hash_sha256 = hashlib.sha256()
        with open(self.file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_sha256.update(chunk)
        return hash_sha256.hexdigest()


class HybridRetriever(BaseRetriever):
    """Hybrid retriever combining BM25 and vector similarity with reranking"""
    
    def __init__(
        self,
        vector_store: Chroma,
        bm25_retriever: BM25Retriever,
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_k: int = 10,
        rerank_top_k: int = 5,
        bm25_weight: float = 0.5,
        vector_weight: float = 0.5
    ):
        super().__init__()
        self.vector_store = vector_store
        self.bm25_retriever = bm25_retriever
        self.reranker = CrossEncoder(reranker_model)
        self.top_k = top_k
        self.rerank_top_k = rerank_top_k
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
    
    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        """Retrieve documents using hybrid approach with reranking"""
        
        # Get BM25 results
        try:
            bm25_docs = self.bm25_retriever.get_relevant_documents(query)[:self.top_k]
        except Exception as e:
            print(f"BM25 retrieval error: {e}")
            bm25_docs = []
        
        # Get vector similarity results
        try:
            vector_docs = self.vector_store.similarity_search(query, k=self.top_k)
        except Exception as e:
            print(f"Vector retrieval error: {e}")
            vector_docs = []
        
        # Combine and deduplicate results
        all_docs = {}
        
        # Add BM25 results
        for doc in bm25_docs:
            doc_key = f"{doc.metadata.get('source_file', '')}_{doc.metadata.get('chunk_index', 0)}"
            if doc_key not in all_docs:
                all_docs[doc_key] = doc
        
        # Add vector results
        for doc in vector_docs:
            doc_key = f"{doc.metadata.get('source_file', '')}_{doc.metadata.get('chunk_index', 0)}"
            if doc_key not in all_docs:
                all_docs[doc_key] = doc
        
        combined_docs = list(all_docs.values())
        
        # Rerank if we have documents
        if combined_docs and len(combined_docs) > 1:
            try:
                # Prepare pairs for reranking
                pairs = [(query, doc.page_content) for doc in combined_docs]
                scores = self.reranker.predict(pairs)
                
                # Sort by reranker scores
                scored_docs = list(zip(combined_docs, scores))
                scored_docs.sort(key=lambda x: x[1], reverse=True)
                
                # Return top reranked documents
                reranked_docs = [doc for doc, score in scored_docs[:self.rerank_top_k]]
                
                # Apply long context reordering
                reorderer = LongContextReorder()
                return reorderer.transform_documents(reranked_docs)
                
            except Exception as e:
                print(f"Reranking error: {e}")
                return combined_docs[:self.rerank_top_k]
        
        return combined_docs[:self.rerank_top_k]


class EnhancedKnowledgeBase:
    """Enhanced knowledge base with hybrid retrieval and reranking"""
    
    def __init__(self, kb_path: str, embedding_model: str = "nomic-embed-text"):
        self.kb_path = Path(kb_path)
        self.kb_path.mkdir(parents=True, exist_ok=True)
        
        self.embeddings = OllamaEmbeddings(model=embedding_model)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=100,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
        # Initialize ChromaDB
        chroma_path = self.kb_path / "chroma_db"
        self.client = chromadb.PersistentClient(path=str(chroma_path))
        
        try:
            self.collection = self.client.get_collection("documents")
        except:
            self.collection = self.client.create_collection("documents")
        
        # Initialize vector store
        self.vector_store = Chroma(
            client=self.client,
            collection_name="documents",
            embedding_function=self.embeddings
        )
        
        # Initialize BM25 retriever
        self.bm25_retriever = None
        self._load_bm25_retriever()
        
        # Metadata file
        self.metadata_file = self.kb_path / "metadata.json"
        self.metadata = self._load_metadata()
    
    def _load_metadata(self) -> Dict:
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r') as f:
                return json.load(f)
        return {"documents": {}, "created": datetime.now().isoformat()}
    
    def _save_metadata(self):
        with open(self.metadata_file, 'w') as f:
            json.dump(self.metadata, f, indent=2)
    
    def _load_bm25_retriever(self):
        """Load BM25 retriever from saved documents"""
        bm25_file = self.kb_path / "bm25_docs.pkl"
        
        if bm25_file.exists():
            try:
                with open(bm25_file, 'rb') as f:
                    docs = pickle.load(f)
                    if docs:
                        self.bm25_retriever = BM25Retriever.from_documents(docs)
                        self.bm25_retriever.k = 10
            except Exception as e:
                print(f"Error loading BM25 retriever: {e}")
                self.bm25_retriever = None
    
    def _save_bm25_retriever(self, docs: List[Document]):
        """Save BM25 retriever documents"""
        bm25_file = self.kb_path / "bm25_docs.pkl"
        
        try:
            with open(bm25_file, 'wb') as f:
                pickle.dump(docs, f)
        except Exception as e:
            print(f"Error saving BM25 retriever: {e}")
    
    def add_documents(self, file_paths: List[str], verbose: bool = True):
        """Add documents to the knowledge base with enhanced processing"""
        all_docs = []
        
        for file_path in file_paths:
            file_path = Path(file_path)
            if not file_path.exists():
                print(f"Warning: File {file_path} does not exist")
                continue
            
            # Check if already processed
            file_hash = self._get_file_hash(file_path)
            if file_hash in self.metadata["documents"]:
                if verbose:
                    print(f"Skipping {file_path.name} (already processed)")
                continue
            
            if verbose:
                print(f"Processing {file_path.name}...")
            
            try:
                # Load document based on type
                chunks = self._load_document(file_path)
                if not chunks:
                    continue
                
                # Split large chunks if needed
                processed_chunks = []
                for chunk in chunks:
                    if len(chunk.content) > 1000:
                        # Split large chunks
                        splits = self.text_splitter.split_text(chunk.content)
                        for i, split_text in enumerate(splits):
                            split_chunk = DocumentChunk(
                                content=split_text,
                                source_file=chunk.source_file,
                                page_number=chunk.page_number,
                                chunk_index=f"{chunk.chunk_index}_{i}",
                                file_hash=chunk.file_hash,
                                added_date=chunk.added_date,
                                chunk_type=f"{chunk.chunk_type}_split"
                            )
                            processed_chunks.append(split_chunk)
                    else:
                        processed_chunks.append(chunk)
                
                # Convert to LangChain documents
                langchain_docs = [chunk.to_langchain_doc() for chunk in processed_chunks]
                
                # Add to vector store
                if langchain_docs:
                    self.vector_store.add_documents(langchain_docs)
                    all_docs.extend(langchain_docs)
                
                # Update metadata
                self.metadata["documents"][file_hash] = {
                    "filename": file_path.name,
                    "path": str(file_path),
                    "chunks": len(processed_chunks),
                    "added_date": datetime.now().isoformat(),
                    "file_type": file_path.suffix.lower()
                }
                
                if verbose:
                    print(f"Added {len(processed_chunks)} chunks from {file_path.name}")
                
            except Exception as e:
                print(f"Error processing {file_path}: {str(e)}")
        
        # Rebuild BM25 retriever with all documents
        if all_docs:
            try:
                # Load existing documents
                existing_docs = []
                bm25_file = self.kb_path / "bm25_docs.pkl"
                if bm25_file.exists():
                    try:
                        with open(bm25_file, 'rb') as f:
                            existing_docs = pickle.load(f)
                    except:
                        existing_docs = []
                
                # Combine all documents
                all_bm25_docs = existing_docs + all_docs
                
                # Create BM25 retriever
                self.bm25_retriever = BM25Retriever.from_documents(all_bm25_docs)
                self.bm25_retriever.k = 10
                
                # Save documents for future loading
                self._save_bm25_retriever(all_bm25_docs)
                
            except Exception as e:
                print(f"Error updating BM25 retriever: {e}")
        
        self._save_metadata()
    
    def _load_document(self, file_path: Path) -> List[DocumentChunk]:
        """Load document based on file type with enhanced processing"""
        suffix = file_path.suffix.lower()
        
        try:
            if suffix == '.pdf':
                loader = EnhancedPDFLoader(str(file_path))
                return loader.load()
                
            elif suffix == '.txt':
                loader = TextLoader(str(file_path))
                docs = loader.load()
                chunks = []
                for doc in docs:
                    chunk = DocumentChunk(
                        content=doc.page_content,
                        source_file=str(file_path),
                        page_number=1,  # Text files don't have page numbers
                        chunk_index=0,
                        file_hash=self._get_file_hash(file_path),
                        added_date=datetime.now().isoformat(),
                        chunk_type="text"
                    )
                    chunks.append(chunk)
                return chunks
                
            elif suffix == '.md':
                loader = UnstructuredMarkdownLoader(str(file_path))
                docs = loader.load()
                chunks = []
                for doc in docs:
                    chunk = DocumentChunk(
                        content=doc.page_content,
                        source_file=str(file_path),
                        page_number=1,
                        chunk_index=0,
                        file_hash=self._get_file_hash(file_path),
                        added_date=datetime.now().isoformat(),
                        chunk_type="markdown"
                    )
                    chunks.append(chunk)
                return chunks
                
            else:
                print(f"Unsupported file type: {suffix}")
                return []
                
        except Exception as e:
            print(f"Error loading {file_path}: {str(e)}")
            return []
    
    def _get_file_hash(self, file_path: Path) -> str:
        """Get SHA-256 hash of file"""
        hash_sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_sha256.update(chunk)
        return hash_sha256.hexdigest()
    
    def get_hybrid_retriever(self, top_k: int = 10, rerank_top_k: int = 5) -> Optional[HybridRetriever]:
        """Get hybrid retriever combining BM25 and vector search"""
        if not self.bm25_retriever:
            print("BM25 retriever not available. Add documents first.")
            return None
            
        return HybridRetriever(
            vector_store=self.vector_store,
            bm25_retriever=self.bm25_retriever,
            top_k=top_k,
            rerank_top_k=rerank_top_k
        )
    
    def search(self, query: str, k: int = 5, use_hybrid: bool = True) -> List[Document]:
        """Search the knowledge base with optional hybrid retrieval"""
        if use_hybrid and self.bm25_retriever:
            try:
                hybrid_retriever = self.get_hybrid_retriever(rerank_top_k=k)
                if hybrid_retriever:
                    return hybrid_retriever.get_relevant_documents(query)
            except Exception as e:
                print(f"Hybrid retrieval failed, falling back to vector search: {e}")
        
        # Fallback to vector search
        return self.vector_store.similarity_search(query, k=k)
    
    def get_stats(self) -> Dict:
        """Get knowledge base statistics"""
        return {
            "total_documents": len(self.metadata["documents"]),
            "total_chunks": sum(doc["chunks"] for doc in self.metadata["documents"].values()),
            "created": self.metadata["created"],
            "bm25_available": self.bm25_retriever is not None
        }


class EnhancedRAGAgent:
    """Enhanced RAG Agent with hybrid retrieval and reranking"""
    
    def __init__(self, kb_path: str, llm_model: str = "llama3.1", embedding_model: str = "nomic-embed-text"):
        self.kb = EnhancedKnowledgeBase(kb_path, embedding_model)
        self.llm = OllamaLLM(model=llm_model)
        self.memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
        
        # Define tools
        self.tools = [
            Tool(
                name="search_knowledge_base",
                description="Search the knowledge base for relevant information using hybrid retrieval (BM25 + vector similarity + reranking). Use this when you need to find specific information from the documents.",
                func=self._search_kb_tool
            ),
            Tool(
                name="get_kb_stats",
                description="Get statistics about the knowledge base (number of documents, chunks, etc.)",
                func=self._get_stats_tool
            )
        ]
        
        # Create agent
        self.agent_executor = self._create_agent()
    
    def _search_kb_tool(self, query: str) -> str:
        """Tool function for searching knowledge base with enhanced metadata"""
        try:
            docs = self.kb.search(query, k=5, use_hybrid=True)
            if not docs:
                return "No relevant documents found in the knowledge base."
            
            results = []
            for i, doc in enumerate(docs, 1):
                source = doc.metadata.get("source_file", "Unknown")
                page_num = doc.metadata.get("page_number", "N/A")
                chunk_type = doc.metadata.get("chunk_type", "text")
                
                content = doc.page_content[:400] + "..." if len(doc.page_content) > 400 else doc.page_content
                
                source_name = Path(source).name if source != "Unknown" else "Unknown"
                page_info = f" (Page {page_num})" if page_num != "N/A" else ""
                
                results.append(f"Result {i} from {source_name}{page_info} [{chunk_type}]:\n{content}\n")
            
            return "\n".join(results)
            
        except Exception as e:
            return f"Error searching knowledge base: {str(e)}"
    
    def _get_stats_tool(self, query: str) -> str:
        """Tool function for getting KB stats"""
        stats = self.kb.get_stats()
        return f"""Knowledge Base Statistics:
- Total documents: {stats['total_documents']}
- Total chunks: {stats['total_chunks']}
- BM25 retrieval available: {stats['bm25_available']}
- Created: {stats['created']}"""
    
    def _create_agent(self):
        """Create the ReAct agent with enhanced prompt"""
        template = """You are an intelligent assistant with access to a comprehensive knowledge base that uses advanced retrieval techniques including BM25, vector similarity, and reranking for optimal results.

You have access to the following tools:
{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

When searching the knowledge base:
- Be specific in your search queries to get the most relevant results
- The system uses hybrid retrieval combining keyword matching (BM25) and semantic similarity
- Results include page numbers when available for easy reference
- Multiple document types are supported (PDF, TXT, MD)

Previous conversation:
{chat_history}

Question: {input}
Thought: {agent_scratchpad}"""

        prompt = PromptTemplate(
            template=template,
            input_variables=["input", "agent_scratchpad", "chat_history", "tools", "tool_names"]
        )
        
        agent = create_react_agent(
            llm=self.llm,
            tools=self.tools,
            prompt=prompt
        )
        
        return AgentExecutor(
            agent=agent,
            tools=self.tools,
            memory=self.memory,
            verbose=True,
            handle_parsing_errors=True,
            max_iterations=3
        )
    
    def query(self, question: str) -> str:
        """Query the RAG agent"""
        try:
            response = self.agent_executor.invoke({"input": question})
            return response["output"]
        except Exception as e:
            return f"Error processing query: {str(e)}"
    
    def add_documents(self, file_paths: List[str]):
        """Add documents to the knowledge base"""
        self.kb.add_documents(file_paths)


def main():
    parser = argparse.ArgumentParser(description="Enhanced Offline RAG Agent with Hybrid Retrieval")
    parser.add_argument("--kb-path", default="./knowledge_base", help="Path to knowledge base directory")
    parser.add_argument("--llm-model", default="llama3.1", help="Ollama LLM model to use")
    parser.add_argument("--embedding-model", default="nomic-embed-text", help="Ollama embedding model to use")
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Add documents command
    add_parser = subparsers.add_parser("add", help="Add documents to knowledge base")
    add_parser.add_argument("files", nargs="+", help="Files to add to knowledge base")
    
    # Chat command
    chat_parser = subparsers.add_parser("chat", help="Start interactive chat")
    
    # Stats command
    stats_parser = subparsers.add_parser("stats", help="Show knowledge base statistics")
    
    # Query command
    query_parser = subparsers.add_parser("query", help="Query the knowledge base")
    query_parser.add_argument("question", help="Question to ask")
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Check if Ollama models are available
    try:
        models = ollama.list()
        available_models = [model['name'] for model in models['models']]
        
        if args.llm_model not in available_models:
            print(f"Warning: LLM model '{args.llm_model}' not found. Available models: {available_models}")
            print(f"Run: ollama pull {args.llm_model}")
            
        if args.embedding_model not in available_models:
            print(f"Warning: Embedding model '{args.embedding_model}' not found.")
            print(f"Run: ollama pull {args.embedding_model}")
            
    except Exception as e:
        print(f"Error connecting to Ollama: {e}")
        print("Make sure Ollama is running and the required models are installed:")
        print(f"  ollama pull {args.llm_model}")
        print(f"  ollama pull {args.embedding_model}")
        return
    
    # Initialize agent
    print(f"Initializing Enhanced RAG Agent with KB path: {args.kb_path}")
    print("Features: PyPDF2/PyMuPDF ingestion, BM25+Vector hybrid retrieval, Cross-encoder reranking")
    
    try:
        agent = EnhancedRAGAgent(args.kb_path, args.llm_model, args.embedding_model)
    except Exception as e:
        print(f"Error initializing agent: {e}")
        return
    
    if args.command == "add":
        print(f"Adding {len(args.files)} file(s) to knowledge base...")
        agent.add_documents(args.files)
        print("Documents added successfully!")
        
    elif args.command == "stats":
        stats = agent.kb.get_stats()
        print("\nKnowledge Base Statistics:")
        print(f"Total documents: {stats['total_documents']}")
        print(f"Total chunks: {stats['total_chunks']}")
        print(f"BM25 retrieval available: {stats['bm25_available']}")
        print(f"Created: {stats['created']}")
        
    elif args.command == "query":
        print(f"\nQuery: {args.question}")
        print("-" * 50)
        response = agent.query(args.question)
        print(f"\nAnswer: {response}")
        
    elif args.command == "chat":
        print("Starting interactive chat with Enhanced RAG Agent.")
        print("Features: Hybrid retrieval, reranking, page number references")
        print("Type 'quit' to exit.")
        print("-" * 50)
        
        while True:
            try:
                question = input("\nYou: ").strip()
                if question.lower() in ['quit', 'exit', 'bye']:
                    print("Goodbye!")
                    break
                
                if not question:
                    continue
                
                print("\nAgent: ", end="", flush=True)
                response = agent.query(question)
                print(response)
                
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except EOFError:
                print("\nGoodbye!")
                break


if __name__ == "__main__":
    main()