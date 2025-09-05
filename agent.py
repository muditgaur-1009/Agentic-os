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
from typing import Dict, List, Optional, Any, Annotated
from dataclasses import dataclass
from enum import Enum

# Core dependencies
import pyaudio
import whisper
import pyttsx3
import requests
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolExecutor
from langgraph.types import Command, interrupt
from langchain.tools import BaseTool
from langchain.schema import HumanMessage, AIMessage
from langchain_core.messages import BaseMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

class TaskStatus(Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXECUTED = "executed"
    ERROR = "error"

@dataclass
class AgentState:
    """State management for the LangGraph agent"""
    messages: List[BaseMessage]
    current_task: Optional[str] = None
    command_to_execute: Optional[str] = None
    task_status: TaskStatus = TaskStatus.PENDING
    execution_result: Optional[str] = None
    user_input: Optional[str] = None
    needs_approval: bool = False
    error_message: Optional[str] = None
    human_feedback: Optional[str] = None
    interrupt_reason: Optional[str] = None

class CommandExecutionTool(BaseTool):
    """Tool for executing command line operations with safety checks"""
    
    name = "execute_command"
    description = "Execute a command line operation safely with user approval"
    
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
        self.tts_engine.say(text)
        self.tts_engine.runAndWait()
    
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
    
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama2"):
        self.base_url = base_url
        self.model = model
        self.llm = ChatOllama(model=model, base_url=base_url)
    
    def generate_response(self, prompt: str) -> str:
        """Generate response using Ollama"""
        try:
            response = self.llm.invoke(prompt)
            return response.content
        except Exception as e:
            return f"Ollama error: {str(e)}"

class LangGraphAgent:
    """LangGraph agent with human approval interrupts"""
    
    def __init__(self, agent_os):
        self.agent_os = agent_os
        self.ollama = agent_os.ollama_client
        self.command_tool = CommandExecutionTool(agent_os)
        self.tool_executor = ToolExecutor([self.command_tool])
        
        # Build the graph
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph state graph with proper interrupts"""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("analyze_request", self._analyze_request)
        workflow.add_node("request_approval", self._request_approval)
        workflow.add_node("execute_command", self._execute_command)
        workflow.add_node("provide_response", self._provide_response)
        workflow.add_node("handle_rejection", self._handle_rejection)
        
        # Set entry point
        workflow.set_entry_point("analyze_request")
        
        # Add edges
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
                "pending": "request_approval"
            }
        )
        
        workflow.add_edge("execute_command", "provide_response")
        workflow.add_edge("provide_response", END)
        workflow.add_edge("handle_rejection", END)
        
        return workflow.compile()
    
    def _analyze_request(self, state: AgentState) -> AgentState:
        """Analyze the user request and determine if command execution is needed"""
        last_message = state.messages[-1].content if state.messages else ""
        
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
            parsed_response = json.loads(ai_response)
            if parsed_response.get("needs_command"):
                state.command_to_execute = parsed_response.get("command")
                state.current_task = parsed_response.get("reasoning")
                state.needs_approval = True
            else:
                state.execution_result = parsed_response.get("response")
                state.needs_approval = False
        except json.JSONDecodeError:
            state.execution_result = ai_response
            state.needs_approval = False
        
        return state
    
    def _should_request_approval(self, state: AgentState) -> str:
        """Determine if approval is needed"""
        return "approve" if state.needs_approval else "direct"
    
    def _request_approval(self, state: AgentState) -> AgentState:
        """Request user approval using LangGraph interrupts"""
        approval_message = f"""
        🤖 I want to execute this command:
        Command: {state.command_to_execute}
        Purpose: {state.current_task}
        
        This requires your approval for security reasons.
        """
        
        # Set interrupt reason for context
        state.interrupt_reason = f"Command approval needed: {state.command_to_execute}"
        
        # Use LangGraph interrupt to pause execution
        user_response = interrupt({
            "message": approval_message,
            "command": state.command_to_execute,
            "task": state.current_task,
            "type": "command_approval"
        })
        
        # The interrupt will pause here until user provides input
        # When resumed, user_response will contain the approval decision
        
        if user_response:
            state.human_feedback = str(user_response)
            
            # Parse approval response
            approval_text = str(user_response).lower()
            if any(word in approval_text for word in ["yes", "approve", "ok", "execute", "proceed"]):
                state.task_status = TaskStatus.APPROVED
                print("✅ Command approved by user")
            elif any(word in approval_text for word in ["no", "reject", "cancel", "stop", "deny"]):
                state.task_status = TaskStatus.REJECTED
                print("❌ Command rejected by user")
            else:
                # If unclear, ask again
                state.task_status = TaskStatus.PENDING
                state.error_message = "Unclear response. Please respond with 'yes' to approve or 'no' to reject."
        else:
            state.task_status = TaskStatus.PENDING
            state.error_message = "No response received"
        
        return state
    
    def _check_approval_status(self, state: AgentState) -> str:
        """Check the approval status"""
        if state.task_status == TaskStatus.APPROVED:
            return "approved"
        elif state.task_status == TaskStatus.REJECTED:
            return "rejected"
        else:
            return "pending"
    
    def _execute_command(self, state: AgentState) -> AgentState:
        """Execute the approved command"""
        if state.command_to_execute:
            result = self.command_tool._run(state.command_to_execute)
            state.execution_result = result
            state.task_status = TaskStatus.EXECUTED
        
        return state
    
    def _handle_rejection(self, state: AgentState) -> AgentState:
        """Handle command rejection"""
        state.execution_result = "Command execution was rejected by the user."
        return state
    
    def _provide_response(self, state: AgentState) -> AgentState:
        """Provide final response to user"""
        if state.execution_result:
            self.agent_os.voice_interface.speak("Task completed. Here's the result.")
            print(f"📋 Result: {state.execution_result}")
        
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
        """Run the LangGraph agent workflow with interrupt handling"""
        try:
            # Initialize state
            initial_state = AgentState(
                messages=[HumanMessage(content=user_input)],
                user_input=user_input
            )
            
            # Execute the graph with interrupt handling
            config = {"recursion_limit": 10}
            
            # Start the workflow
            graph_runner = self.agent.graph.stream(initial_state, config=config)
            
            for output in graph_runner:
                print(f"🔄 Processing: {list(output.keys())}")
                
                # Handle interrupts
                if "interrupt" in output:
                    interrupt_data = output["interrupt"]
                    self._handle_interrupt(interrupt_data, graph_runner)
        
        except Exception as e:
            error_msg = f"Agent workflow error: {str(e)}"
            print(f"❌ {error_msg}")
            self.voice_interface.speak("I encountered an error processing your request.")
    
    def _handle_interrupt(self, interrupt_data: dict, graph_runner):
        """Handle LangGraph interrupts for human approval"""
        interrupt_type = interrupt_data.get("type", "unknown")
        
        if interrupt_type == "command_approval":
            # Voice interaction for approval
            self.voice_interface.speak("I need your approval to execute a command.")
            
            approval_message = interrupt_data.get("message", "")
            command = interrupt_data.get("command", "")
            task = interrupt_data.get("task", "")
            
            print(approval_message)
            print(f"💻 Command: {command}")
            print(f"🎯 Task: {task}")
            print("\nSpeak 'yes' to approve or 'no' to reject:")
            
            # Get voice approval
            approval_audio = self.voice_interface.listen_for_audio(duration=10)
            
            if approval_audio:
                approval_text = approval_audio.lower()
                
                if any(word in approval_text for word in ["yes", "approve", "ok", "execute", "proceed"]):
                    self.voice_interface.speak("Command approved. Executing now.")
                    # Resume with approval
                    try:
                        graph_runner.update({"human_feedback": "approved"})
                    except:
                        pass
                elif any(word in approval_text for word in ["no", "reject", "cancel", "stop", "deny"]):
                    self.voice_interface.speak("Command rejected.")
                    # Resume with rejection
                    try:
                        graph_runner.update({"human_feedback": "rejected"})
                    except:
                        pass
                else:
                    self.voice_interface.speak("I didn't understand. Treating as rejection for safety.")
                    try:
                        graph_runner.update({"human_feedback": "rejected"})
                    except:
                        pass
            else:
                self.voice_interface.speak("No response received. Command rejected for safety.")
                try:
                    graph_runner.update({"human_feedback": "rejected"})
                except:
                    pass

def main():
    """Main entry point"""
    try:
        agent_os = AgentOS()
        agent_os.start()
    except Exception as e:
        print(f"Failed to start Agent OS: {e}")

if __name__ == "__main__":
    main()