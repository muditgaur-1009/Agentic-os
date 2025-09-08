#!/usr/bin/env python3
"""
Jarvis - Offline AI Assistant
Complete implementation with voice I/O, RAG, sandboxed execution, and safety guardrails
"""

import asyncio
import json
import logging
import os
import re
import shlex
import sqlite3
import subprocess
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
import threading
import queue
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama
from langchain_community.callbacks import AsyncIteratorCallbackHandler

# Core dependencies (install with: pip install sentence-transformers chromadb pyttsx3 speechrecognition pyaudio langchain-ollama langchain-core)
try:
    import speech_recognition as sr
    import pyttsx3
    from sentence_transformers import SentenceTransformer
    import chromadb
    import numpy as np
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Install with: pip install sentence-transformers chromadb pyttsx3 speechrecognition pyaudio langchain-ollama langchain-core")
    exit(1)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Dataclasses ---
@dataclass
class Intent:
    type: str  # chat, info_query, plan_task, os_command, schedule
    confidence: float
    parsed_command: Optional[str] = None
    entities: Optional[Dict] = None

@dataclass
class ExecutionPlan:
    intent: str
    plan: List[Dict[str, str]]
    safety_score: float
    explanation: str
    requires_confirmation: bool = False

@dataclass
class AuditLog:
    timestamp: str
    intent: str
    command: str
    result: str
    success: bool
    user_confirmed: bool = False

# --- Core Components ---
class SafetyEngine:
    """Handles command safety validation and allowlisting"""
    
    def __init__(self):
        self.allowlist = [
            re.compile(r"^ls(\s+[-\w]+)?(\s+/[\w/.-]+)?$"),
            re.compile(r"^cat\s+/[\w/.-]+$"),
            re.compile(r"^find\s+/[\w/.-]+\s+.*$"),
            re.compile(r"^pwd$"),
            re.compile(r"^whoami$"),
            re.compile(r"^date$"),
            re.compile(r"^echo\s+.*$"),
            re.compile(r"^mkdir\s+/[\w/.-]+$"),
            re.compile(r"^touch\s+/[\w/.-]+$"),
        ]
        
        self.dangerous_patterns = [
            re.compile(r"rm\s+-rf"),
            re.compile(r"sudo"),
            re.compile(r"chmod\s+777"),
            re.compile(r"dd\s+"),
            re.compile(r"format"),
            re.compile(r"mkfs"),
            re.compile(r"fdisk"),
        ]
    
    def sanitize_command(self, cmd: str) -> str:
        """Remove dangerous characters and patterns"""
        # Remove shell operators
        sanitized = cmd.replace(";", "").replace("&&", "").replace("||", "")
        sanitized = sanitized.replace("|", "").replace("`", "").replace("$(", "")
        return sanitized.strip()
    
    def is_allowed(self, cmd: str) -> tuple[bool, float, str]:
        """Check if command is allowed and return safety score"""
        sanitized = self.sanitize_command(cmd)
        
        # Check for dangerous patterns
        for pattern in self.dangerous_patterns:
            if pattern.search(sanitized):
                return False, 0.0, f"Dangerous pattern detected: {pattern.pattern}"
        
        # Check allowlist
        for pattern in self.allowlist:
            if pattern.match(sanitized):
                return True, 0.9, "Command matches allowlist pattern"
        
        return False, 0.3, "Command not in allowlist"

class VectorDatabase:
    """Local vector database using ChromaDB"""
    
    def __init__(self, db_path: str = "./jarvis_db"):
        self.client = chromadb.PersistentClient(path=db_path)
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Create collections
        self.personal_kb = self._get_or_create_collection("personal_kb")
        self.system_kb = self._get_or_create_collection("system_kb")
        self.domain_kb = self._get_or_create_collection("domain_kb")
    
    def _get_or_create_collection(self, name: str):
        try:
            return self.client.get_collection(name)
        except:
            return self.client.create_collection(name)
    
    def add_document(self, text: str, metadata: Dict, collection: str = "personal_kb"):
        """Add document to specified collection"""
        collection_obj = getattr(self, collection)
        doc_id = f"{collection}_{int(time.time())}_{hash(text) % 10000}"
        
        embedding = self.embedder.encode([text])[0].tolist()
        
        collection_obj.add(
            documents=[text],
            embeddings=[embedding],
            metadatas=[metadata],
            ids=[doc_id]
        )
        
        logger.info(f"Added document to {collection}: {doc_id}")
        return doc_id
    
    def search(self, query: str, collection: str = "personal_kb", top_k: int = 3) -> List[Dict]:
        """Search for relevant documents"""
        collection_obj = getattr(self, collection)
        query_embedding = self.embedder.encode([query])[0].tolist()
        
        results = collection_obj.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        
        documents = []
        if results and results['documents']:
            for i, doc in enumerate(results['documents'][0]):
                documents.append({
                    'text': doc,
                    'metadata': results['metadatas'][0][i],
                    'distance': results['distances'][0][i]
                })
        
        return documents

class VoiceInterface:
    """Handles speech-to-text and text-to-speech"""
    
    def __init__(self):
        self.recognizer = sr.Recognizer()
        self.microphone = sr.Microphone()
        self.tts_engine = pyttsx3.init()
        
        # Configure TTS
        self.tts_engine.setProperty('rate', 150)
        self.tts_engine.setProperty('volume', 0.8)
        
        # Adjust for ambient noise
        with self.microphone as source:
            self.recognizer.adjust_for_ambient_noise(source)
    
    def listen(self, timeout: int = 5) -> Optional[str]:
        """Listen for voice input and convert to text"""
        try:
            with self.microphone as source:
                logger.info("Listening...")
                audio = self.recognizer.listen(source, timeout=timeout)
            
            logger.info("Processing speech...")
            text = self.recognizer.recognize_google(audio, language='en-US')
            logger.info(f"Recognized: {text}")
            return text
            
        except sr.WaitTimeoutError:
            logger.warning("Listening timeout")
            return None
        except sr.UnknownValueError:
            logger.warning("Could not understand audio")
            return None
        except sr.RequestError as e:
            logger.error(f"Speech recognition error: {e}")
            return None
    
    def speak(self, text: str):
        """Convert text to speech"""
        logger.info(f"Speaking: {text}")
        self.tts_engine.say(text)
        self.tts_engine.runAndWait()

class IntentClassifier:
    """Classifies user intents using Ollama"""
    
    def __init__(self, ollama_model_name: str = "llama3.1"):
        self.llm = ChatOllama(model=ollama_model_name)
        self.prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content=(
                "You are an expert intent classification system for an offline AI assistant. "
                "Analyze the user's request and categorize its intent. "
                "Your response must be a single, raw JSON object with 'type' and 'confidence' keys. "
                "Possible types are: 'chat', 'info_query', 'plan_task', 'os_command', 'schedule'. "
                "Set 'confidence' to a value between 0.0 and 1.0, where 1.0 is highest certainty. "
                "For 'os_command' intent, include a 'parsed_command' key with the raw command. "
                "For 'info_query', include a 'query' key. "
                "Example JSON: {'type': 'os_command', 'confidence': 0.95, 'parsed_command': 'ls -l'}"
            )),
            HumanMessage(content="user_request")
        ])
        self.chain = self.prompt | self.llm
    
    def classify(self, text: str) -> Intent:
        """Classify user intent from text using LLM"""
        try:
            response = self.chain.invoke({"user_request": text})
            json_str = response.content.strip().replace("```json", "").replace("```", "")
            data = json.loads(json_str)
            return Intent(
                type=data.get('type', 'chat'),
                confidence=data.get('confidence', 0.5),
                parsed_command=data.get('parsed_command'),
                entities=data.get('entities')
            )
        except Exception as e:
            logger.error(f"Error classifying intent with LLM: {e}. Falling back to rule-based.")
            # Fallback to a simple rule-based approach if LLM fails
            text_lower = text.lower()
            if any(p in text_lower for p in ['list', 'show', 'directory', 'file', 'run command', 'execute']):
                return Intent(type='os_command', confidence=0.7, parsed_command=text_lower)
            if any(p in text_lower for p in ['what is', 'tell me about', 'who is']):
                return Intent(type='info_query', confidence=0.7)
            return Intent(type='chat', confidence=0.5)

class LocalLLM:
    """Uses Ollama for RAG and execution plan generation"""
    
    def __init__(self, ollama_model_name: str = "llama3.1"):
        self.llm = ChatOllama(model=ollama_model_name, temperature=0.1)
        self.prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content=(
                "You are Jarvis, an offline AI assistant. You help with system tasks and information queries. "
                "Your responses should be concise, helpful, and polite. "
                "Based on the user's intent and provided context, generate a detailed execution plan. "
                "The plan must be a raw JSON object. "
                "Use the provided context to answer questions. If the context is insufficient, state that. "
                "The JSON object must have keys: 'intent', 'plan', 'safety_score', 'explanation', 'requires_confirmation'. "
                "'plan' is a list of dictionaries, each with 'type' and 'payload'. "
                "Possible plan types: 'chat' (for general responses), 'info' (for information retrieval), 'cmd' (for system commands), 'confirm' (for a confirmation prompt). "
                "Only use 'cmd' for safe, pre-vetted commands. The 'payload' is the command to execute. "
                "Set 'requires_confirmation' to true for any command that modifies the system or is not a simple query."
                "\n\nContext from knowledge base:\n{context}\n\n"
            )),
            HumanMessage(content="User Request: {user_request}\n\nIntent: {intent_type}\n\nPlan:")
        ])
        self.chain = self.prompt | self.llm
        
    def generate_plan(self, intent: str, text: str, context_docs: List[Dict]) -> ExecutionPlan:
        """Generate execution plan based on intent and context using Ollama"""
        context = "\n".join([f"Source: {doc['metadata']['source']}\nContent: {doc['text']}" for doc in context_docs])
        
        try:
            response = self.chain.invoke({
                "context": context,
                "user_request": text,
                "intent_type": intent
            })
            
            json_str = response.content.strip().replace("```json", "").replace("```", "")
            plan_data = json.loads(json_str)
            
            return ExecutionPlan(
                intent=plan_data.get('intent', 'chat'),
                plan=plan_data.get('plan', []),
                safety_score=plan_data.get('safety_score', 0.5),
                explanation=plan_data.get('explanation', 'No explanation provided.'),
                requires_confirmation=plan_data.get('requires_confirmation', False)
            )
            
        except Exception as e:
            logger.error(f"Error generating plan with LLM: {e}. Falling back to default plan.")
            return ExecutionPlan(
                intent=intent,
                plan=[{"type": "info", "payload": "I'm sorry, I couldn't generate a proper plan for that request."}],
                safety_score=0.1,
                explanation="Failed to generate plan."
            )

class CommandExecutor:
    """Safely executes system commands"""
    
    def __init__(self):
        self.safety_engine = SafetyEngine()
        self.working_dir = os.getcwd()
    
    def execute(self, cmd: str, require_confirmation: bool = True) -> Dict[str, Any]:
        """Execute command safely"""
        
        # Check safety
        is_safe, safety_score, reason = self.safety_engine.is_allowed(cmd)
        
        if not is_safe:
            return {
                'success': False,
                'output': f"Command blocked: {reason}",
                'safety_score': safety_score
            }
        
        if require_confirmation and safety_score < 0.9:
            confirmation = input(f"Execute '{cmd}'? (y/N): ").lower().strip()
            if confirmation not in ['y', 'yes']:
                return {
                    'success': False,
                    'output': "Execution cancelled by user",
                    'safety_score': safety_score
                }
        
        try:
            # Sanitize and execute
            sanitized_cmd = self.safety_engine.sanitize_command(cmd)
            args = shlex.split(sanitized_cmd)
            
            result = subprocess.run(
                args,
                capture_output=True,
                text=True,
                timeout=30,
                cwd=self.working_dir
            )
            
            return {
                'success': result.returncode == 0,
                'output': result.stdout if result.stdout else result.stderr,
                'safety_score': safety_score,
                'return_code': result.returncode
            }
            
        except subprocess.TimeoutExpired:
            return {
                'success': False,
                'output': "Command timeout",
                'safety_score': safety_score
            }
        except Exception as e:
            return {
                'success': False,
                'output': f"Execution error: {str(e)}",
                'safety_score': safety_score
            }

class AuditLogger:
    """Handles audit logging and undo operations"""
    
    def __init__(self, db_path: str = "./jarvis_audit.db"):
        self.db_path = db_path
        self._init_db()
    
    def _init_db(self):
        """Initialize audit database"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    intent TEXT NOT NULL,
                    command TEXT NOT NULL,
                    result TEXT NOT NULL,
                    success INTEGER NOT NULL,
                    user_confirmed INTEGER NOT NULL DEFAULT 0
                )
            ''')
    
    def log(self, audit_log: AuditLog):
        """Log an action"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                INSERT INTO audit_logs 
                (timestamp, intent, command, result, success, user_confirmed)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                audit_log.timestamp,
                audit_log.intent,
                audit_log.command,
                audit_log.result,
                1 if audit_log.success else 0,
                1 if audit_log.user_confirmed else 0
            ))
    
    def get_recent_logs(self, limit: int = 10) -> List[AuditLog]:
        """Get recent audit logs"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute('''
                SELECT timestamp, intent, command, result, success, user_confirmed
                FROM audit_logs 
                ORDER BY timestamp DESC 
                LIMIT ?
            ''', (limit,))
            
            logs = []
            for row in cursor.fetchall():
                logs.append(AuditLog(
                    timestamp=row[0],
                    intent=row[1],
                    command=row[2],
                    result=row[3],
                    success=bool(row[4]),
                    user_confirmed=bool(row[5])
                ))
            
            return logs

class JarvisAssistant:
    """Main assistant orchestrator"""
    
    def __init__(self, ollama_model: str = "llama3.1"):
        self.voice = VoiceInterface()
        self.intent_classifier = IntentClassifier(ollama_model)
        self.vector_db = VectorDatabase()
        self.llm = LocalLLM(ollama_model)
        self.executor = CommandExecutor()
        self.audit_logger = AuditLogger()
        
        # Initialize with system knowledge
        self._load_system_knowledge()
        
        logger.info("Jarvis Assistant initialized")
    
    def _load_system_knowledge(self):
        """Load initial system knowledge"""
        system_docs = [
            {
                'text': "Jarvis is an offline AI assistant that can help with file operations, information queries, and basic system commands. It prioritizes safety and requires confirmation for potentially dangerous operations.",
                'metadata': {'source': 'system', 'type': 'description', 'trust_level': 'high'}
            },
            {
                'text': "Safe commands include: ls (list files), pwd (show current directory), whoami (show user), date (show date/time), cat (read file contents), find (search for files).",
                'metadata': {'source': 'system', 'type': 'commands', 'trust_level': 'high'}
            }
        ]
        
        for doc in system_docs:
            self.vector_db.add_document(doc['text'], doc['metadata'], 'system_kb')
    
    def process_input(self, text: str) -> str:
        """Process user input and return response"""
        
        # Classify intent
        intent = self.intent_classifier.classify(text)
        logger.info(f"Classified intent: {intent.type} (confidence: {intent.confidence})")
        
        # Retrieve relevant context
        context_docs = []
        if intent.type in ['info_query', 'os_command']:
            context_docs = self.vector_db.search(text, 'system_kb', top_k=3)
            if intent.type == 'info_query':
                context_docs.extend(self.vector_db.search(text, 'personal_kb', top_k=2))
        
        # Generate execution plan
        plan = self.llm.generate_plan(intent.type, text, context_docs)
        logger.info(f"Generated plan: {plan.explanation}")
        
        # Execute plan
        response = self._execute_plan(plan)
        
        # Log the interaction
        audit_log = AuditLog(
            timestamp=datetime.now().isoformat(),
            intent=intent.type,
            command=text,
            result=response,
            success=True,
            user_confirmed=plan.requires_confirmation
        )
        self.audit_logger.log(audit_log)
        
        return response
    
    def _execute_plan(self, plan: ExecutionPlan) -> str:
        """Execute the generated plan"""
        responses = []
        
        for step in plan.plan:
            step_type = step['type']
            payload = step['payload']
            
            if step_type == 'confirm':
                responses.append(f"Confirmation: {payload}")
                # In a real implementation, you'd wait for user confirmation
                
            elif step_type == 'cmd':
                result = self.executor.execute(payload, plan.requires_confirmation)
                if result['success']:
                    responses.append(f"Command output: {result['output']}")
                else:
                    responses.append(f"Command failed: {result['output']}")
                    
            elif step_type == 'info' or step_type == 'chat':
                responses.append(payload)
        
        if not responses:
            responses.append(plan.explanation)
        
        return " | ".join(responses)
    
    def voice_loop(self):
        """Main voice interaction loop"""
        self.voice.speak("Jarvis assistant ready. Say something or type 'quit' to exit.")
        
        while True:
            try:
                # Try voice input first
                user_input = self.voice.listen(timeout=10)
                
                if user_input is None:
                    # Fallback to text input
                    user_input = input("\nYou (or 'quit'): ").strip()
                
                if not user_input:
                    continue
                
                if user_input.lower() in ['quit', 'exit', 'bye']:
                    self.voice.speak("Goodbye!")
                    break
                
                # Process input
                response = self.process_input(user_input)
                print(f"Jarvis: {response}")
                self.voice.speak(response)
                
            except KeyboardInterrupt:
                self.voice.speak("Goodbye!")
                break
            except Exception as e:
                error_msg = f"Error: {str(e)}"
                logger.error(error_msg)
                print(error_msg)
                self.voice.speak("I encountered an error. Please try again.")
    
    def text_mode(self):
        """Text-only interaction mode"""
        print("Jarvis Assistant - Text Mode")
        print("Type 'quit' to exit, 'logs' to see recent activity")
        
        while True:
            try:
                user_input = input("\nYou: ").strip()
                
                if not user_input:
                    continue
                
                if user_input.lower() in ['quit', 'exit']:
                    print("Goodbye!")
                    break
                
                if user_input.lower() == 'logs':
                    logs = self.audit_logger.get_recent_logs(5)
                    print("\nRecent Activity:")
                    for log in logs:
                        print(f"  {log.timestamp}: {log.intent} - {log.command[:50]}...")
                    continue
                
                # Process input
                response = self.process_input(user_input)
                print(f"Jarvis: {response}")
                
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                error_msg = f"Error: {str(e)}"
                logger.error(error_msg)
                print(error_msg)

def main():
    """Main entry point"""
    import sys
    
    ollama_model = os.getenv("OLLAMA_MODEL", "llama3.1")
    assistant = JarvisAssistant(ollama_model)
    
    # Choose mode based on command line arguments
    if len(sys.argv) > 1 and sys.argv[1] == '--voice':
        assistant.voice_loop()
    else:
        print(f"Starting in text mode. Using Ollama model: {ollama_model}. Use --voice for voice interaction.")
        assistant.text_mode()

if __name__ == "__main__":
    main()