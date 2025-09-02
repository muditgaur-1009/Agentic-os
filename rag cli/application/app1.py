#!/usr/bin/env python3
"""
Offline RAG Application with Ollama Integration
A completely offline Retrieval-Augmented Generation system with GUI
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
from typing import List, Dict, Optional, Tuple
import argparse
import subprocess
import shutil
from dataclasses import dataclass, asdict
import logging
from concurrent.futures import ThreadPoolExecutor
import time

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class DocumentChunk:
    """Document chunk with metadata"""
    text: str
    metadata: Dict
    embedding: Optional[List[float]] = None
    page_image: Optional[str] = None  # Base64 encoded image

class OfflineEmbeddings:
    """Simple offline embedding using TF-IDF or word counts"""
    
    def __init__(self):
        self.vocabulary = {}
        self.idf_scores = {}
        self.is_fitted = False
    
    def fit(self, texts: List[str], embedding_dim: int = 28):
        """Fit the embedding model on texts with fixed embedding dimension"""
        from collections import Counter
        import math
        import hashlib
    
        if not texts:
            logger.warning("No texts provided for fitting embeddings")
            return
    
        word_counts = Counter()
        doc_word_sets = []
    
        for text in texts:
            if not text or not text.strip():
                continue
            words = text.lower().split()
            doc_word_sets.append(set(words))
            word_counts.update(words)
        
        if not word_counts:
            logger.warning("No words found in texts")
            return
        
        filtered_words = [word for word, count in word_counts.items() if count >= 2]
        
        self.vocabulary = {}
        self.idf_scores = {}
        n_docs = len(doc_word_sets)
        
        for word in filtered_words:
            # Hash each word into one of embedding_dim slots
            idx = int(hashlib.md5(word.encode()).hexdigest(), 16) % embedding_dim
            self.vocabulary[word] = idx
            doc_freq = sum(1 for word_set in doc_word_sets if word in word_set)
            self.idf_scores[word] = math.log(n_docs / (doc_freq + 1))
        
        self.embedding_dim = embedding_dim
        self.is_fitted = True
        logger.info(f"Fitted embeddings model with fixed {embedding_dim} dimensions")
    
    def embed_text(self, text: str) -> List[float]:
        """Generate embedding for a single text"""
        if not self.is_fitted:
            logger.warning("Embeddings model not fitted yet, returning zero vector")
            return [0.0] * 100  # Return a default small vector
        
        if not text or not text.strip():
            return [0.0] * len(self.vocabulary)
        
        words = text.lower().split()
        if not words:
            return [0.0] * len(self.vocabulary)
        
        word_counts = Counter(words)
        
        # Create TF-IDF vector with proper bounds checking
        vocab_size = len(self.vocabulary)
        embedding = [0.0] * vocab_size
        text_length = len(words)
        
        for word, count in word_counts.items():
            if word in self.vocabulary:
                word_idx = self.vocabulary[word]
                # Double-check bounds to prevent index error
                if 0 <= word_idx < vocab_size:
                    tf = count / text_length
                    idf = self.idf_scores.get(word, 0.0)
                    embedding[word_idx] = tf * idf
                else:
                    logger.warning(f"Word index out of bounds: {word} -> {word_idx}")
        
        # Normalize vector
        norm = math.sqrt(sum(x*x for x in embedding))
        if norm > 0:
            embedding = [x/norm for x in embedding]
        
        return embedding
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts"""
        if not texts:
            return []
        return [self.embed_text(text) for text in texts]

class OllamaClient:
    """Client for interacting with Ollama"""
    
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.2:1b"):
        self.base_url = base_url
        self.model = model
    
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
    
    def generate_response(self, prompt: str, context: str = "") -> str:
        """Generate response using Ollama"""
        try:
            full_prompt = f"Context: {context}\n\nQuestion: {prompt}\n\nAnswer:"
            
            payload = {
                "model": self.model,
                "prompt": full_prompt,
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
                return f"Error: {response.status_code} - {response.text}"
                
        except requests.exceptions.Timeout:
            return "Error: Request timed out. The model might be taking too long to respond."
        except Exception as e:
            return f"Error generating response: {str(e)}"

class KnowledgeBase:
    """Local knowledge base management"""
    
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
        
        # Initialize embeddings
        self.embeddings = OfflineEmbeddings()
        self._load_embeddings_model()
        
        # Initialize SQLite for metadata
        self.db_path = self.data_dir / "metadata.db"
        self._init_database()
    
    def _init_database(self):
        """Initialize SQLite database for metadata"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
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
                FOREIGN KEY (document_id) REFERENCES documents (id)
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
        """Extract text and page images from PDF"""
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
        """Add document to knowledge base"""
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
                if progress_callback:
                    progress_callback(f"Document {file_path.name} already exists")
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
                    if progress_callback:
                        progress_callback(f"Error processing PDF: {e}")
                    return False
            else:
                # For other file types, just extract text
                try:
                    with open(dest_path, 'r', encoding='utf-8') as f:
                        text = f.read()
                    pages_data = [(text, None, 1)]
                except Exception as e:
                    logger.error(f"Error reading text file: {e}")
                    if progress_callback:
                        progress_callback(f"Error reading file: {e}")
                    return False
            
            if not pages_data:
                logger.error("No content extracted from document")
                if progress_callback:
                    progress_callback("No content found in document")
                return False
            
            # Create chunks
            chunks = []
            all_texts = []
            
            for page_text, page_image, page_num in pages_data:
                if not page_text or not page_text.strip():
                    continue
                
                # Simple chunking strategy
                words = page_text.split()
                chunk_size = 500  # words per chunk
                overlap = 50
                
                for i in range(0, len(words), chunk_size - overlap):
                    chunk_text = ' '.join(words[i:i + chunk_size])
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
                            logger.warning(f"Could not save image for chunk {chunk_id}: {e}")
                            image_path = None
                    
                    chunk = DocumentChunk(
                        text=chunk_text,
                        metadata={
                            'document_id': doc_id,
                            'filename': file_path.name,
                            'page_number': page_num,
                            'chunk_index': len(chunks),
                            'file_path': str(dest_path)
                        },
                        page_image=page_image
                    )
                    
                    chunks.append(chunk)
                    all_texts.append(chunk_text)
            
            if not chunks:
                logger.error("No valid chunks created from document")
                if progress_callback:
                    progress_callback("No valid content chunks found")
                return False
            
            if progress_callback:
                progress_callback("Generating embeddings...")
            
            # Get existing texts and fit embeddings model
            existing_texts = self._get_all_texts()
            all_corpus_texts = existing_texts + all_texts
            
            if all_corpus_texts:
                try:
                    self.embeddings.fit(all_corpus_texts)
                    self._save_embeddings_model()
                except Exception as e:
                    logger.error(f"Error fitting embeddings: {e}")
                    if progress_callback:
                        progress_callback(f"Error generating embeddings: {e}")
                    return False
            
            # Generate embeddings for new chunks
            try:
                embeddings = self.embeddings.embed_documents(all_texts)
                
                # Validate embeddings
                if not embeddings or len(embeddings) != len(chunks):
                    logger.error("Mismatch between embeddings and chunks")
                    return False
                
                for emb in embeddings:
                    if not isinstance(emb, list) or not emb:
                        logger.error("Invalid embedding generated")
                        return False
                        
            except Exception as e:
                logger.error(f"Error generating embeddings: {e}")
                if progress_callback:
                    progress_callback(f"Error generating embeddings: {e}")
                return False
            
            # Add to ChromaDB
            if chunks and embeddings:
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
                    if progress_callback:
                        progress_callback(f"Error saving to vector store: {e}")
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
                        INSERT INTO chunks (id, document_id, chunk_index, page_number, text, chunk_size, page_image_path)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, (f"{doc_id}_chunk_{chunk.metadata['chunk_index']}", doc_id, 
                          chunk.metadata['chunk_index'], chunk.metadata['page_number'],
                          chunk.text, len(chunk.text), image_path_str))
                
                conn.commit()
                conn.close()
                
                logger.info(f"Successfully added document: {file_path.name} ({len(chunks)} chunks)")
                if progress_callback:
                    progress_callback(f"Successfully processed {file_path.name}")
                return True
                
            except Exception as e:
                logger.error(f"Error saving to database: {e}")
                if progress_callback:
                    progress_callback(f"Error saving to database: {e}")
                conn.close()
                return False
            
        except Exception as e:
            logger.error(f"Error adding document: {e}")
            if progress_callback:
                progress_callback(f"Error: {str(e)}")
            return False
    
    def _get_all_texts(self) -> List[str]:

        """Get all existing texts from the database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT text FROM chunks WHERE text IS NOT NULL AND text != ''")
            texts = [row[0] for row in cursor.fetchall() if row[0] and row[0].strip()]
            conn.close()
            return texts
        except Exception as e:
            logger.error(f"Error getting existing texts: {e}")
            return []
    
    def search(self, query: str, k: int = 5) -> List[Dict]:
        """Search for relevant documents"""
        try:
            # Generate query embedding
            query_embedding = self.embeddings.embed_text(query)
            
            # Search in ChromaDB
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=k
            )
            
            # Get additional metadata from SQLite
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            search_results = []
            for i, doc_id in enumerate(results['ids'][0]):
                cursor.execute("""
                    SELECT c.*, d.filename, d.file_path 
                    FROM chunks c 
                    JOIN documents d ON c.document_id = d.id 
                    WHERE c.id = ?
                """, (doc_id,))
                
                row = cursor.fetchone()
                if row:
                    result = {
                        'text': results['documents'][0][i],
                        'metadata': results['metadatas'][0][i],
                        'distance': results['distances'][0][i] if 'distances' in results else 0,
                        'page_number': row[3],
                        'filename': row[7],
                        'file_path': row[8],
                        'page_image_path': row[6]
                    }
                    search_results.append(result)
            
            conn.close()
            return search_results
            
        except Exception as e:
            logger.error(f"Error searching: {e}")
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
            conn.commit()
            conn.close()
            
            # Clear files
            for subdir in ["documents", "images", "chunks"]:
                dir_path = self.data_dir / subdir
                if dir_path.exists():
                    shutil.rmtree(dir_path)
                    dir_path.mkdir(exist_ok=True)
            
            # Reset embeddings
            self.embeddings = OfflineEmbeddings()
            
            logger.info("Knowledge base cleared successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error clearing knowledge base: {e}")
            return False

class RAGApplication:
    """Main RAG Application with GUI"""
    
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Offline RAG Application")
        self.root.geometry("1200x800")
        
        # Initialize components
        self.ollama_client = OllamaClient()
        self.knowledge_base = KnowledgeBase()
        
        # GUI variables
        self.current_query = tk.StringVar()
        self.selected_model = tk.StringVar(value="llama3.2")
        
        self.setup_gui()
        self.check_ollama_status()
    
    def setup_gui(self):
        """Setup the GUI interface"""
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
        
        # Status label
        self.status_label = ttk.Label(control_frame, text="Checking Ollama...", foreground="orange")
        self.status_label.pack(side=tk.LEFT, padx=(10, 0))
        
        # Buttons frame
        buttons_frame = ttk.Frame(control_frame)
        buttons_frame.pack(side=tk.RIGHT)
        
        ttk.Button(buttons_frame, text="Upload Documents", command=self.upload_documents).pack(side=tk.LEFT, padx=5)
        ttk.Button(buttons_frame, text="Knowledge Base Stats", command=self.show_stats).pack(side=tk.LEFT, padx=5)
        ttk.Button(buttons_frame, text="Clear Knowledge Base", command=self.clear_knowledge_base).pack(side=tk.LEFT, padx=5)
        
        # Create notebook for tabs
        notebook = ttk.Notebook(main_frame)
        notebook.pack(fill=tk.BOTH, expand=True)
        
        # Chat tab
        chat_frame = ttk.Frame(notebook)
        notebook.add(chat_frame, text="Chat Interface")
        
        # Query input frame
        query_frame = ttk.Frame(chat_frame)
        query_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(query_frame, text="Ask a question:").pack(anchor=tk.W)
        
        input_frame = ttk.Frame(query_frame)
        input_frame.pack(fill=tk.X, pady=(5, 0))
        
        self.query_entry = ttk.Entry(input_frame, textvariable=self.current_query, font=("Arial", 11))
        self.query_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
        self.query_entry.bind('<Return>', lambda e: self.process_query())
        
        self.ask_button = ttk.Button(input_frame, text="Ask", command=self.process_query)
        self.ask_button.pack(side=tk.RIGHT)
        
        # Response area
        response_frame = ttk.Frame(chat_frame)
        response_frame.pack(fill=tk.BOTH, expand=True)
        
        # Create paned window for response and sources
        paned = ttk.PanedWindow(response_frame, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True)
        
        # Left frame for chat response
        left_frame = ttk.Frame(paned)
        paned.add(left_frame, weight=2)
        
        ttk.Label(left_frame, text="Response:").pack(anchor=tk.W)
        self.response_text = scrolledtext.ScrolledText(left_frame, wrap=tk.WORD, height=20, font=("Arial", 10))
        self.response_text.pack(fill=tk.BOTH, expand=True)
        
        # Right frame for sources
        right_frame = ttk.Frame(paned)
        paned.add(right_frame, weight=1)
        
        ttk.Label(right_frame, text="Sources & References:").pack(anchor=tk.W)
        
        # Sources listbox with scrollbar
        sources_frame = ttk.Frame(right_frame)
        sources_frame.pack(fill=tk.BOTH, expand=True)
        
        self.sources_listbox = tk.Listbox(sources_frame, font=("Arial", 9))
        sources_scrollbar = ttk.Scrollbar(sources_frame, orient=tk.VERTICAL, command=self.sources_listbox.yview)
        self.sources_listbox.configure(yscrollcommand=sources_scrollbar.set)
        
        self.sources_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sources_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.sources_listbox.bind('<<ListboxSelect>>', self.show_source_details)
        
        # Document Viewer tab
        viewer_frame = ttk.Frame(notebook)
        notebook.add(viewer_frame, text="Document Viewer")
        
        # Document browser
        browser_frame = ttk.Frame(viewer_frame)
        browser_frame.pack(fill=tk.BOTH, expand=True)
        
        # Left panel for document list
        left_panel = ttk.Frame(browser_frame)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        
        ttk.Label(left_panel, text="Documents:").pack(anchor=tk.W)
        self.docs_listbox = tk.Listbox(left_panel, width=30)
        self.docs_listbox.pack(fill=tk.BOTH, expand=True)
        self.docs_listbox.bind('<<ListboxSelect>>', self.load_document_viewer)
        
        # Right panel for document content
        right_panel = ttk.Frame(browser_frame)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # Document content area
        content_paned = ttk.PanedWindow(right_panel, orient=tk.VERTICAL)
        content_paned.pack(fill=tk.BOTH, expand=True)
        
        # Text content
        text_frame = ttk.Frame(content_paned)
        content_paned.add(text_frame, weight=1)
        
        ttk.Label(text_frame, text="Document Content:").pack(anchor=tk.W)
        self.doc_text = scrolledtext.ScrolledText(text_frame, wrap=tk.WORD, height=15)
        self.doc_text.pack(fill=tk.BOTH, expand=True)
        
        # Image preview
        image_frame = ttk.Frame(content_paned)
        content_paned.add(image_frame, weight=1)
        
        ttk.Label(image_frame, text="Page Preview:").pack(anchor=tk.W)
        self.image_label = ttk.Label(image_frame, text="No image selected")
        self.image_label.pack(fill=tk.BOTH, expand=True)
        
        # Progress bar
        self.progress_var = tk.StringVar(value="Ready")
        self.progress_label = ttk.Label(main_frame, textvariable=self.progress_var)
        self.progress_label.pack(pady=(10, 0))
        
        self.progress_bar = ttk.Progressbar(main_frame, mode='indeterminate')
        self.progress_bar.pack(fill=tk.X, pady=(5, 0))
        
        # Load existing documents
        self.refresh_document_list()
    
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
            model_combo = None
            for widget in self.root.winfo_children():
                if isinstance(widget, ttk.Frame):
                    for child in widget.winfo_children():
                        if isinstance(child, ttk.Frame):
                            for subchild in child.winfo_children():
                                if isinstance(subchild, ttk.Combobox):
                                    subchild['values'] = models
                                    if models and self.selected_model.get() not in models:
                                        self.selected_model.set(models[0])
                                    break
        else:
            self.status_label.config(text="❌ Ollama Not Available", foreground="red")
    
    def upload_documents(self):
        """Handle document upload"""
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
        """Process documents in background thread"""
        def process():
            self.root.after(0, lambda: self.progress_bar.start())
            
            for i, file_path in enumerate(file_paths):
                progress_msg = f"Processing {Path(file_path).name} ({i+1}/{len(file_paths)})..."
                self.root.after(0, lambda msg=progress_msg: self.progress_var.set(msg))
                
                success = self.knowledge_base.add_document(
                    file_path, 
                    progress_callback=lambda msg: self.root.after(0, lambda m=msg: self.progress_var.set(m))
                )
                
                if not success:
                    self.root.after(0, lambda: messagebox.showerror("Error", f"Failed to process {Path(file_path).name}"))
            
            self.root.after(0, lambda: self.progress_bar.stop())
            self.root.after(0, lambda: self.progress_var.set("Ready"))
            self.root.after(0, self.refresh_document_list)
            self.root.after(0, lambda: messagebox.showinfo("Success", f"Processed {len(file_paths)} document(s) successfully!"))
        
        threading.Thread(target=process, daemon=True).start()
    
    def process_query(self):
        """Process user query"""
        query = self.current_query.get().strip()
        if not query:
            return
        
        if not self.ollama_client.is_available():
            messagebox.showerror("Error", "Ollama is not available. Please start Ollama first.")
            return
        
        def process():
            self.root.after(0, lambda: self.progress_bar.start())
            self.root.after(0, lambda: self.progress_var.set("Searching documents..."))
            
            # Search for relevant documents
            search_results = self.knowledge_base.search(query, k=5)
            
            if not search_results:
                response = "I couldn't find any relevant information in the knowledge base to answer your question."
                self.root.after(0, lambda: self.display_response(response, []))
                self.root.after(0, lambda: self.progress_bar.stop())
                self.root.after(0, lambda: self.progress_var.set("Ready"))
                return
            
            # Prepare context from search results
            context = "\n\n".join([
                f"Source: {result['filename']} (Page {result['page_number']})\n{result['text']}"
                for result in search_results
            ])
            
            self.root.after(0, lambda: self.progress_var.set("Generating response..."))
            
            # Generate response using Ollama
            response = self.ollama_client.generate_response(query, context)
            
            self.root.after(0, lambda: self.display_response(response, search_results))
            self.root.after(0, lambda: self.progress_bar.stop())
            self.root.after(0, lambda: self.progress_var.set("Ready"))
        
        threading.Thread(target=process, daemon=True).start()
    
    def display_response(self, response: str, sources: List[Dict]):
        """Display response and sources in GUI"""
        # Clear previous response
        self.response_text.delete(1.0, tk.END)
        self.sources_listbox.delete(0, tk.END)
        
        # Display response
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.response_text.insert(tk.END, f"[{timestamp}] Q: {self.current_query.get()}\n\n")
        self.response_text.insert(tk.END, f"A: {response}\n\n")
        self.response_text.insert(tk.END, "="*50 + "\n\n")
        
        # Display sources
        for i, source in enumerate(sources):
            source_text = f"{i+1}. {source['filename']} (Page {source['page_number']}) - Score: {source['distance']:.3f}"
            self.sources_listbox.insert(tk.END, source_text)
        
        # Store sources for reference
        self.current_sources = sources
        
        # Clear query
        self.current_query.set("")
    
    def show_source_details(self, event):
        """Show detailed source information when source is selected"""
        selection = self.sources_listbox.curselection()
        if not selection or not hasattr(self, 'current_sources'):
            return
        
        source = self.current_sources[selection[0]]
        
        # Create popup window for source details
        detail_window = tk.Toplevel(self.root)
        detail_window.title(f"Source: {source['filename']} - Page {source['page_number']}")
        detail_window.geometry("800x600")
        
        # Create frames
        main_detail_frame = ttk.Frame(detail_window)
        main_detail_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Source info
        info_frame = ttk.Frame(main_detail_frame)
        info_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(info_frame, text=f"File: {source['filename']}", font=("Arial", 12, "bold")).pack(anchor=tk.W)
        ttk.Label(info_frame, text=f"Page: {source['page_number']}", font=("Arial", 10)).pack(anchor=tk.W)
        ttk.Label(info_frame, text=f"Relevance Score: {source['distance']:.4f}", font=("Arial", 10)).pack(anchor=tk.W)
        
        # Content and image
        content_paned = ttk.PanedWindow(main_detail_frame, orient=tk.HORIZONTAL)
        content_paned.pack(fill=tk.BOTH, expand=True)
        
        # Text content
        text_frame = ttk.Frame(content_paned)
        content_paned.add(text_frame, weight=1)
        
        ttk.Label(text_frame, text="Text Content:").pack(anchor=tk.W)
        text_widget = scrolledtext.ScrolledText(text_frame, wrap=tk.WORD, height=20)
        text_widget.pack(fill=tk.BOTH, expand=True)
        text_widget.insert(tk.END, source['text'])
        text_widget.config(state=tk.DISABLED)
        
        # Image preview
        image_frame = ttk.Frame(content_paned)
        content_paned.add(image_frame, weight=1)
        
        ttk.Label(image_frame, text="Page Preview:").pack(anchor=tk.W)
        
        # Load and display image
        if source.get('page_image_path') and Path(source['page_image_path']).exists():
            try:
                img = Image.open(source['page_image_path'])
                img.thumbnail((400, 500), Image.Resampling.LANCZOS)
                photo = ImageTk.PhotoImage(img)
                
                image_label = ttk.Label(image_frame, image=photo)
                image_label.image = photo  # Keep a reference
                image_label.pack(pady=10)
            except Exception as e:
                ttk.Label(image_frame, text=f"Could not load image: {e}").pack(pady=10)
        else:
            ttk.Label(image_frame, text="No page preview available").pack(pady=10)
        
        # Open file button
        ttk.Button(info_frame, text="Open Original File", 
                  command=lambda: self.open_file(source['file_path'])).pack(anchor=tk.W, pady=(5, 0))
    
    def open_file(self, file_path: str):
        """Open file with default system application"""
        try:
            if sys.platform == "win32":
                os.startfile(file_path)
            elif sys.platform == "darwin":
                subprocess.run(["open", file_path])
            else:
                subprocess.run(["xdg-open", file_path])
        except Exception as e:
            messagebox.showerror("Error", f"Could not open file: {e}")
    
    def refresh_document_list(self):
        """Refresh the document list in viewer tab"""
        try:
            stats = self.knowledge_base.get_stats()
            self.docs_listbox.delete(0, tk.END)
            
            for filename, chunk_count in stats['documents']:
                self.docs_listbox.insert(tk.END, f"{filename} ({chunk_count} chunks)")
        except Exception as e:
            logger.error(f"Error refreshing document list: {e}")
    
    def load_document_viewer(self, event):
        """Load selected document in viewer"""
        selection = self.docs_listbox.curselection()
        if not selection:
            return
        
        selected_text = self.docs_listbox.get(selection[0])
        filename = selected_text.split(" (")[0]  # Extract filename
        
        try:
            conn = sqlite3.connect(self.knowledge_base.db_path)
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT c.text, c.page_number, c.page_image_path
                FROM chunks c
                JOIN documents d ON c.document_id = d.id
                WHERE d.filename = ?
                ORDER BY c.page_number, c.chunk_index
            """, (filename,))
            
            chunks = cursor.fetchall()
            conn.close()
            
            if chunks:
                # Display first chunk's text
                self.doc_text.delete(1.0, tk.END)
                full_text = "\n\n".join([chunk[0] for chunk in chunks])
                self.doc_text.insert(tk.END, full_text)
                
                # Display first page image if available
                first_image_path = chunks[0][2]
                if first_image_path and Path(first_image_path).exists():
                    try:
                        img = Image.open(first_image_path)
                        img.thumbnail((300, 400), Image.Resampling.LANCZOS)
                        photo = ImageTk.PhotoImage(img)
                        
                        self.image_label.config(image=photo, text="")
                        self.image_label.image = photo
                    except Exception as e:
                        self.image_label.config(text=f"Error loading image: {e}", image="")
                        self.image_label.image = None
                else:
                    self.image_label.config(text="No preview available", image="")
                    self.image_label.image = None
        
        except Exception as e:
            logger.error(f"Error loading document: {e}")
            messagebox.showerror("Error", f"Could not load document: {e}")
    
    def show_stats(self):
        """Show knowledge base statistics"""
        stats = self.knowledge_base.get_stats()
        
        stats_window = tk.Toplevel(self.root)
        stats_window.title("Knowledge Base Statistics")
        stats_window.geometry("500x400")
        
        frame = ttk.Frame(stats_window)
        frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Overall stats
        ttk.Label(frame, text="Knowledge Base Statistics", font=("Arial", 14, "bold")).pack(anchor=tk.W, pady=(0, 10))
        ttk.Label(frame, text=f"Total Documents: {stats['total_documents']}", font=("Arial", 11)).pack(anchor=tk.W)
        ttk.Label(frame, text=f"Total Chunks: {stats['total_chunks']}", font=("Arial", 11)).pack(anchor=tk.W, pady=(0, 10))
        
        # Documents list
        ttk.Label(frame, text="Documents:", font=("Arial", 12, "bold")).pack(anchor=tk.W)
        
        # Create treeview for documents
        tree_frame = ttk.Frame(frame)
        tree_frame.pack(fill=tk.BOTH, expand=True, pady=(5, 0))
        
        tree = ttk.Treeview(tree_frame, columns=("chunks",), show="tree headings")
        tree.heading("#0", text="Document")
        tree.heading("chunks", text="Chunks")
        tree.column("chunks", width=100)
        
        scrollbar = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=scrollbar.set)
        
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        for filename, chunk_count in stats['documents']:
            tree.insert("", tk.END, text=filename, values=(chunk_count,))
    
    def clear_knowledge_base(self):
        """Clear entire knowledge base"""
        result = messagebox.askyesno(
            "Confirm Clear",
            "Are you sure you want to clear the entire knowledge base?\nThis action cannot be undone."
        )
        
        if result:
            def clear():
                self.root.after(0, lambda: self.progress_bar.start())
                self.root.after(0, lambda: self.progress_var.set("Clearing knowledge base..."))
                
                success = self.knowledge_base.clear_all()
                
                self.root.after(0, lambda: self.progress_bar.stop())
                self.root.after(0, lambda: self.progress_var.set("Ready"))
                
                if success:
                    self.root.after(0, lambda: messagebox.showinfo("Success", "Knowledge base cleared successfully!"))
                    self.root.after(0, self.refresh_document_list)
                    self.root.after(0, lambda: self.response_text.delete(1.0, tk.END))
                    self.root.after(0, lambda: self.sources_listbox.delete(0, tk.END))
                else:
                    self.root.after(0, lambda: messagebox.showerror("Error", "Failed to clear knowledge base"))
            
            threading.Thread(target=clear, daemon=True).start()
    
    def run(self):
        """Run the application"""
        self.root.mainloop()

def check_dependencies():
    """Check if required dependencies are installed"""
    required_packages = [
        'tkinter', 'PIL', 'fitz', 'chromadb', 'numpy', 'requests'
    ]
    
    missing = []
    for package in required_packages:
        try:
            if package == 'tkinter':
                import tkinter
            elif package == 'PIL':
                from PIL import Image
            elif package == 'fitz':
                import fitz
            elif package == 'chromadb':
                import chromadb
            elif package == 'numpy':
                import numpy
            elif package == 'requests':
                import requests
        except ImportError:
            missing.append(package)
    
    if missing:
        print(f"Missing required packages: {missing}")
        print("Install them with: pip install pymupdf pillow chromadb numpy requests")
        return False
    
    return True

def check_ollama():
    """Check if Ollama is available"""
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code == 200:
            models = response.json().get('models', [])
            print(f"✅ Ollama is running with {len(models)} models available")
            return True
    except:
        pass
    
    print("❌ Ollama is not running or not available")
    print("Please start Ollama first:")
    print("  1. Install Ollama: https://ollama.ai/")
    print("  2. Run: ollama serve")
    print("  3. Pull a model: ollama pull llama3.2")
    return False

def setup_environment():
    """Setup the application environment"""
    print("🚀 Setting up Offline RAG Application...")
    
    # Check dependencies
    if not check_dependencies():
        return False
    
    # Check Ollama (optional - app can still run without it)
    check_ollama()
    
    # Create knowledge base directory
    kb_dir = Path("./knowledge_base")
    kb_dir.mkdir(exist_ok=True)
    
    print("✅ Environment setup complete!")
    return True

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Offline RAG Application with Ollama")
    parser.add_argument("--setup", action="store_true", help="Setup environment and check dependencies")
    parser.add_argument("--data-dir", default="./knowledge_base", help="Knowledge base data directory")
    
    args = parser.parse_args()
    
    if args.setup:
        setup_environment()
        return
    
    # Check basic requirements
    if not check_dependencies():
        print("Please install required dependencies first.")
        print("Run: python rag_app.py --setup")
        return
    
    try:
        app = RAGApplication()
        print("🚀 Starting Offline RAG Application...")
        print("📁 Knowledge base directory: ./knowledge_base")
        print("🌐 Ollama endpoint: http://localhost:11434")
        app.run()
    except KeyboardInterrupt:
        print("\n👋 Application stopped by user")
    except Exception as e:
        print(f"❌ Error starting application: {e}")

if __name__ == "__main__":
    main()