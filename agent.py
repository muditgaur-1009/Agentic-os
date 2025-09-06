#!/usr/bin/env python3
"""
Agent OS - Voice-Controlled System with LangGraph Agents
Features:
- Whisper speech recognition
- Ollama integration for AI reasoning
- LangGraph agents with human approval interrupts
- Command line execution with subprocess
- Text-to-speech voice responses
"""

import asyncio
import json
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Dict, List, Optional, Any, Annotated, TypedDict
from dataclasses import dataclass
from enum import Enum

# Core dependencies
import pyaudio
import whisper
import pyttsx3
import requests

# LangGraph and LangChain imports (corrected)
from langgraph.graph import StateGraph, END, START
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.tools import BaseTool
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

class TaskStatus(Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXECUTED = "executed"
    ERROR = "error"

class AgentState(TypedDict):
    """State management for the LangGraph agent"""
    messages: List[BaseMessage]
    current_task: Optional[str]
    command_to_execute: Optional[str]
    task_status: str  # Using string instead of TaskStatus for JSON serialization
    execution_result: Optional[str]
    user_input: Optional[str]
    needs_approval: bool
    error_message: Optional[str]
    human_feedback: Optional[str]
    interrupt_reason: Optional[str]

class CommandExecutionTool(BaseTool):
    """Tool for executing command line operations with safety checks"""
    
    name: str = "execute_command"
    description: str = "Execute a command line operation safely with user approval"
    
    def __init__(self, agent_os):
        super().__init__()
        self.agent_os = agent_os
    
    def _run(self, command: str) -> str:
        """Execute command with safety checks"""
        if not self._is_safe_command(command):
            return f"UNSAFE COMMAND REJECTED: {command}"
        
        try:
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=30
            )
            
            output = f"Exit Code: {result.returncode}\n"
            if result.stdout:
                output += f"STDOUT:\n{result.stdout}\n"
            if result.stderr:
                output += f"STDERR:\n{result.stderr}\n"
            
            return output
        except subprocess.TimeoutExpired:
            return "Command execution timed out (30s limit)"
        except Exception as e:
            return f"Execution error: {str(e)}"
    
    def _is_safe_command(self, command: str) -> bool:
        """Basic safety check for commands"""
        dangerous_commands = [
            'rm -rf /', 'dd if=', 'mkfs', 'format',
            'del /s', 'rmdir /s', 'shutdown', 'reboot',
            'sudo rm', '> /dev/', 'chmod 000'
        ]
        
        command_lower = command.lower()
        return not any(dangerous in command_lower for dangerous in dangerous_commands)

class VoiceInterface:
    """Handles speech recognition and text-to-speech"""
    
    def __init__(self):
        self.whisper_model = whisper.load_model("base")
        self.tts_engine = pyttsx3.init()
        self.audio_format = pyaudio.paInt16
        self.channels = 1
        self.rate = 16000
        self.chunk = 1024
        self.is_recording = False
        
        # Configure TTS
        self.tts_engine.setProperty('rate', 200)
        self.tts_engine.setProperty('volume', 0.9)
        
    def speak(self, text: str):
        """Convert text to speech"""
        print(f"🔊 Speaking: {text}")
        try:
            self.tts_engine.say(text)
            self.tts_engine.runAndWait()
        except Exception as e:
            print(f"TTS Error: {e}")
    
    def listen_for_audio(self, duration: int = 5) -> Optional[str]:
        """Record audio and transcribe with Whisper"""
        print("🎤 Listening for audio input...")
        
        audio = pyaudio.PyAudio()
        
        try:
            # Record audio
            stream = audio.open(
                format=self.audio_format,
                channels=self.channels,
                rate=self.rate,
                input=True,
                frames_per_buffer=self.chunk
            )
            
            frames = []
            for _ in range(int(self.rate / self.chunk * duration)):
                data = stream.read(self.chunk)
                frames.append(data)
            
            stream.stop_stream()
            stream.close()
            
            # Save to temporary file
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_audio:
                wf = wave.open(temp_audio.name, 'wb')
                wf.setnchannels(self.channels)
                wf.setsampwidth(audio.get_sample_size(self.audio_format))
                wf.setframerate(self.rate)
                wf.writeframes(b''.join(frames))
                wf.close()
                
                # Transcribe with Whisper
                result = self.whisper_model.transcribe(temp_audio.name)
                transcribed_text = result["text"].strip()
                
                # Clean up
                Path(temp_audio.name).unlink()
                
                if transcribed_text:
                    print(f"🎯 Transcribed: {transcribed_text}")
                    return transcribed_text
                else:
                    print("❌ No speech detected")
                    return None
                    
        except Exception as e:
            print(f"❌ Audio processing error: {e}")
            return None
        finally:
            audio.terminate()

class OllamaClient:
    """Client for interacting with Ollama"""
    
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.2"):
        self.base_url = base_url
        self.model = model
        try:
            self.llm = ChatOllama(model=model, base_url=base_url)
        except Exception as e:
            print(f"Warning: Could not initialize Ollama client: {e}")
            self.llm = None
    
    def generate_response(self, prompt: str) -> str:
        """Generate response using Ollama"""
        if not self.llm:
            return "Ollama is not available. Please ensure Ollama is running."
        
        try:
            response = self.llm.invoke(prompt)
            return response.content
        except Exception as e:
            return f"Ollama error: {str(e)}"

class LangGraphAgent:
    """LangGraph agent with human approval system"""
    
    def __init__(self, agent_os):
        self.agent_os = agent_os
        self.ollama = agent_os.ollama_client
        self.command_tool = CommandExecutionTool(agent_os)
        
        # Build the graph
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph state graph"""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("analyze_request", self._analyze_request)
        workflow.add_node("request_approval", self._request_approval)
        workflow.add_node("execute_command", self._execute_command)
        workflow.add_node("provide_response", self._provide_response)
        workflow.add_node("handle_rejection", self._handle_rejection)
        
        # Set entry point
        workflow.set_entry_point("analyze_request")
        
        # Add edges with proper routing
        workflow.add_conditional_edges(
            "analyze_request",
            self._should_request_approval,
            {
                "approve": "request_approval",
                "direct": "provide_response"
            }
        )
        
        workflow.add_conditional_edges(
            "request_approval",
            self._check_approval_status,
            {
                "approved": "execute_command",
                "rejected": "handle_rejection",
                "pending": END  # Exit if approval is still pending
            }
        )
        
        workflow.add_edge("execute_command", "provide_response")
        workflow.add_edge("provide_response", END)
        workflow.add_edge("handle_rejection", END)
        
        # Add memory checkpointer
        memory = MemorySaver()
        return workflow.compile(checkpointer=memory)
    
    def _analyze_request(self, state: AgentState) -> AgentState:
        """Analyze the user request and determine if command execution is needed"""
        last_message = state["messages"][-1].content if state["messages"] else ""
        
        prompt = f"""
        Analyze this user request: "{last_message}"
        
        Determine if this requires executing a command line operation.
        If yes, suggest the exact command to execute.
        If no, provide a helpful response.
        
        Respond in JSON format:
        {{
            "needs_command": true/false,
            "command": "command to execute (if needed)",
            "reasoning": "explanation of what you want to do",
            "response": "response to user (if no command needed)"
        }}
        """
        
        ai_response = self.ollama.generate_response(prompt)
        
        try:
            # Try to extract JSON from the response
            start_idx = ai_response.find('{')
            end_idx = ai_response.rfind('}') + 1
            
            if start_idx != -1 and end_idx > start_idx:
                json_str = ai_response[start_idx:end_idx]
                parsed_response = json.loads(json_str)
                
                if parsed_response.get("needs_command"):
                    state["command_to_execute"] = parsed_response.get("command")
                    state["current_task"] = parsed_response.get("reasoning")
                    state["needs_approval"] = True
                    state["task_status"] = TaskStatus.PENDING.value
                else:
                    state["execution_result"] = parsed_response.get("response")
                    state["needs_approval"] = False
                    state["task_status"] = TaskStatus.EXECUTED.value
            else:
                # If no JSON found, treat as direct response
                state["execution_result"] = ai_response
                state["needs_approval"] = False
                state["task_status"] = TaskStatus.EXECUTED.value
                
        except json.JSONDecodeError:
            state["execution_result"] = ai_response
            state["needs_approval"] = False
            state["task_status"] = TaskStatus.EXECUTED.value
        
        return state
    
    def _should_request_approval(self, state: AgentState) -> str:
        """Determine if approval is needed"""
        return "approve" if state["needs_approval"] else "direct"
    
    def _request_approval(self, state: AgentState) -> AgentState:
        """Request user approval through voice interface"""
        approval_message = f"""
        I want to execute this command:
        Command: {state['command_to_execute']}
        Purpose: {state['current_task']}
        
        This requires your approval for security reasons.
        """
        
        print("🤖 " + approval_message)
        print(f"💻 Command: {state['command_to_execute']}")
        print(f"🎯 Task: {state['current_task']}")
        print("\nSpeak 'yes' to approve or 'no' to reject:")
        
        self.agent_os.voice_interface.speak("I need your approval to execute a command.")
        
        # Get voice approval
        approval_audio = self.agent_os.voice_interface.listen_for_audio(duration=10)
        
        if approval_audio:
            approval_text = approval_audio.lower()
            state["human_feedback"] = approval_audio
            
            if any(word in approval_text for word in ["yes", "approve", "ok", "execute", "proceed"]):
                state["task_status"] = TaskStatus.APPROVED.value
                print("✅ Command approved by user")
                self.agent_os.voice_interface.speak("Command approved. Executing now.")
            elif any(word in approval_text for word in ["no", "reject", "cancel", "stop", "deny"]):
                state["task_status"] = TaskStatus.REJECTED.value
                print("❌ Command rejected by user")
                self.agent_os.voice_interface.speak("Command rejected.")
            else:
                state["task_status"] = TaskStatus.REJECTED.value
                state["error_message"] = "Unclear response. Treating as rejection for safety."
                print("⚠️ Unclear response, rejecting for safety")
                self.agent_os.voice_interface.speak("I didn't understand. Treating as rejection for safety.")
        else:
            state["task_status"] = TaskStatus.REJECTED.value
            state["error_message"] = "No response received"
            print("❌ No response received, rejecting for safety")
            self.agent_os.voice_interface.speak("No response received. Command rejected for safety.")
        
        return state
    
    def _check_approval_status(self, state: AgentState) -> str:
        """Check the approval status"""
        status = state["task_status"]
        if status == TaskStatus.APPROVED.value:
            return "approved"
        elif status == TaskStatus.REJECTED.value:
            return "rejected"
        else:
            return "pending"
    
    def _execute_command(self, state: AgentState) -> AgentState:
        """Execute the approved command"""
        if state["command_to_execute"]:
            print(f"🔧 Executing command: {state['command_to_execute']}")
            result = self.command_tool.run(state["command_to_execute"])
            state["execution_result"] = result
            state["task_status"] = TaskStatus.EXECUTED.value
        
        return state
    
    def _handle_rejection(self, state: AgentState) -> AgentState:
        """Handle command rejection"""
        state["execution_result"] = "Command execution was rejected by the user."
        state["task_status"] = TaskStatus.REJECTED.value
        return state
    
    def _provide_response(self, state: AgentState) -> AgentState:
        """Provide final response to user"""
        if state["execution_result"]:
            self.agent_os.voice_interface.speak("Task completed. Here's the result.")
            print(f"📋 Result: {state['execution_result']}")
        
        return state

class AgentOS:
    """Main Agent OS class orchestrating all components"""
    
    def __init__(self):
        print("🚀 Initializing Agent OS...")
        
        # Initialize components
        self.voice_interface = VoiceInterface()
        self.ollama_client = OllamaClient()
        self.agent = LangGraphAgent(self)
        
        # State management
        self.conversation_history = []
        self.is_running = False
        
        print("✅ Agent OS initialized successfully!")
    
    def start(self):
        """Start the Agent OS main loop"""
        self.is_running = True
        self.voice_interface.speak("Agent OS is now active. How can I help you?")
        
        print("\n" + "="*50)
        print("🎯 AGENT OS - Voice Controlled AI System")
        print("="*50)
        print("Commands:")
        print("- Speak naturally to interact")
        print("- Say 'exit' or 'quit' to stop")
        print("- Say 'help' for assistance")
        print("="*50 + "\n")
        
        try:
            while self.is_running:
                self._process_voice_input()
        except KeyboardInterrupt:
            print("\n👋 Shutting down Agent OS...")
            self.voice_interface.speak("Goodbye!")
        except Exception as e:
            print(f"❌ Fatal error: {e}")
            self.voice_interface.speak("A fatal error occurred. Shutting down.")
    
    def _process_voice_input(self):
        """Process voice input and execute agent workflow"""
        # Listen for voice input
        user_input = self.voice_interface.listen_for_audio(duration=8)
        
        if not user_input:
            return
        
        # Handle system commands
        if user_input.lower() in ["exit", "quit", "stop"]:
            self.is_running = False
            return
        
        if user_input.lower() in ["help"]:
            help_text = "I can help you execute command line operations, answer questions, and perform various tasks. Just speak naturally and I'll understand."
            self.voice_interface.speak(help_text)
            return
        
        # Process with agent
        self._run_agent_workflow(user_input)
    
    def _run_agent_workflow(self, user_input: str):
        """Run the LangGraph agent workflow"""
        try:
            # Initialize state
            initial_state: AgentState = {
                "messages": [HumanMessage(content=user_input)],
                "current_task": None,
                "command_to_execute": None,
                "task_status": TaskStatus.PENDING.value,
                "execution_result": None,
                "user_input": user_input,
                "needs_approval": False,
                "error_message": None,
                "human_feedback": None,
                "interrupt_reason": None
            }
            
            # Execute the graph
            config = {"configurable": {"thread_id": "main"}}
            
            # Run the workflow
            final_state = None
            for output in self.agent.graph.stream(initial_state, config=config):
                print(f"🔄 Processing: {list(output.keys())}")
                final_state = output
                
            print("✅ Workflow completed")
            
        except Exception as e:
            error_msg = f"Agent workflow error: {str(e)}"
            print(f"❌ {error_msg}")
            self.voice_interface.speak("I encountered an error processing your request.")

def main():
    """Main entry point"""
    try:
        # Check dependencies
        required_packages = [
            "pyaudio", "whisper", "pyttsx3", "requests", 
            "langgraph", "langchain_ollama", "pydantic"
        ]
        
        missing_packages = []
        for package in required_packages:
            try:
                __import__(package)
            except ImportError:
                missing_packages.append(package)
        
        if missing_packages:
            print(f"❌ Missing required packages: {', '.join(missing_packages)}")
            print("Please install them using:")
            print(f"pip install {' '.join(missing_packages)}")
            return
        
        agent_os = AgentOS()
        agent_os.start()
    except Exception as e:
        print(f"Failed to start Agent OS: {e}")

if __name__ == "__main__":
    main()