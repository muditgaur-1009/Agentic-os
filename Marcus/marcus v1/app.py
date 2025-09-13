#!/usr/bin/env python3
"""
Marcus - Agentic Windows CLI Companion with LangGraph
Professional voice-enabled agent with execution interrupts and safety controls
"""

import os
import sys
import json
import logging
import ctypes
import subprocess
import threading
import asyncio
from typing import Dict, List, Optional, Tuple, Any, TypedDict, Annotated
from dataclasses import dataclass
from pathlib import Path
import re
from datetime import datetime

# Core LangGraph imports
try:
    from langgraph.graph import StateGraph, END, START
    from langgraph.checkpoint.memory import MemorySaver
    from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
    from langchain_core.tools import tool
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    # Use a simpler LLM fallback instead of vLLM
    from langchain_community.llms import Ollama
except ImportError as e:
    print(f"Missing LangGraph dependencies: {e}")
    print("Install with: pip install langgraph langchain-community langchain-core")
    sys.exit(1)

# Voice and Windows imports
try:
    import speech_recognition as sr
    import pyttsx3
    import win32com.client
    import winsound
    # Optional imports for advanced voice features
    try:
        import webrtcvad
        from pydub import AudioSegment
        from pydub.playback import play
        ADVANCED_VOICE = True
    except ImportError:
        ADVANCED_VOICE = False
        print("Advanced voice features disabled. Install: pip install webrtcvad pydub")
except ImportError as e:
    print(f"Missing voice/Windows dependencies: {e}")
    print("Install with: pip install speechrecognition pyttsx3 pywin32")
    sys.exit(1)


# State definition for LangGraph
class MarcusState(TypedDict):
    messages: Annotated[List, "Messages in conversation"]
    user_input: str
    intent: str
    command: str
    requires_confirmation: bool
    is_safe: bool
    execution_approved: bool
    output: str
    voice_enabled: bool
    approval_pending: bool  # New field for handling approvals


@dataclass
class CommandIntent:
    """Structured intent with command mapping"""
    category: str
    subcategory: str
    command_template: str
    requires_admin: bool = False
    is_destructive: bool = False
    description: str = ""


class MarcusAgent:
    """Main Marcus Agent with LangGraph workflow"""
    
    def __init__(self, model_name: str = "llama2", voice_enabled: bool = True, use_ollama: bool = True):
        self.model_name = model_name
        self.voice_enabled = voice_enabled
        self.use_ollama = use_ollama
        self.setup_logging()
        self.setup_voice_components()
        self.setup_llm()
        self.setup_command_mappings()
        self.setup_graph()
        
    def setup_logging(self):
        """Configure logging for audit trail"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('marcus_audit.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger('Marcus')

    def setup_voice_components(self):
        """Initialize voice recognition and TTS"""
        if self.voice_enabled:
            self.recognizer = sr.Recognizer()
            self.microphone = sr.Microphone()
            
            # Setup TTS with Windows SAPI
            self.tts_engine = pyttsx3.init('sapi5')
            self.tts_engine.setProperty('rate', 180)
            self.tts_engine.setProperty('volume', 0.9)
            
            # Setup VAD if available
            if ADVANCED_VOICE:
                try:
                    self.vad = webrtcvad.Vad(2)  # Aggressiveness level 2
                except:
                    self.vad = None
            
            # Calibrate microphone
            try:
                with self.microphone as source:
                    self.recognizer.adjust_for_ambient_noise(source, duration=1)
            except Exception as e:
                self.logger.warning(f"Microphone calibration failed: {e}")

    def setup_llm(self):
        """Initialize LLM with fallback options"""
        self.llm = None
        
        if self.use_ollama:
            try:
                # Try Ollama first (local, reliable)
                self.llm = Ollama(model=self.model_name, temperature=0.1)
                self.logger.info(f"Using Ollama with model: {self.model_name}")
            except Exception as e:
                self.logger.warning(f"Ollama setup failed: {e}")
        
        # If LLM setup fails, we'll use rule-based intent extraction
        if self.llm is None:
            self.logger.info("Using rule-based intent extraction (no LLM)")

    def setup_command_mappings(self):
        """Define comprehensive command intent mappings"""
        self.command_mappings = {
            # System Information & Monitoring
            "check_cpu": CommandIntent("system", "monitoring", "wmic cpu get loadpercentage /value", description="Check CPU usage"),
            "show_processes": CommandIntent("system", "monitoring", "tasklist", description="Show running processes"),
            "kill_process": CommandIntent("system", "monitoring", "taskkill /F /IM {process_name}", True, True, "Terminate process"),
            "memory_usage": CommandIntent("system", "monitoring", "wmic OS get TotalVisibleMemorySize,FreePhysicalMemory /value", description="Check memory usage"),
            "disk_usage": CommandIntent("system", "monitoring", "wmic logicaldisk get Size,FreeSpace,Caption", description="Check disk usage"),
            "battery_report": CommandIntent("system", "power", "powercfg /batteryreport", True, description="Generate battery report"),
            
            # File & Folder Management
            "create_folder": CommandIntent("file", "management", "mkdir {folder_name}", description="Create folder"),
            "delete_folder": CommandIntent("file", "management", "rmdir /S /Q {folder_name}", False, True, "Delete folder"),
            "list_files": CommandIntent("file", "management", "dir {path}", description="List files in directory"),
            "find_file": CommandIntent("file", "search", "dir /s /b {search_path}\\*{filename}*", description="Search for files"),
            "delete_temp": CommandIntent("file", "cleanup", "del /q /f /s %temp%\\*", False, True, "Clean temporary files"),
            "copy_file": CommandIntent("file", "management", "copy {source} {destination}", description="Copy file"),
            
            # Network & Connectivity
            "check_ip": CommandIntent("network", "info", "ipconfig", description="Show IP configuration"),
            "ping_host": CommandIntent("network", "test", "ping {host}", description="Ping host"),
            "list_ports": CommandIntent("network", "info", "netstat -ano", description="List open ports"),
            "wifi_disable": CommandIntent("network", "control", "netsh interface set interface \"Wi-Fi\" admin=disable", True, description="Disable Wi-Fi"),
            "wifi_enable": CommandIntent("network", "control", "netsh interface set interface \"Wi-Fi\" admin=enable", True, description="Enable Wi-Fi"),
            
            # System Administration
            "create_user": CommandIntent("admin", "user", "net user {username} {password} /add", True, description="Create user account"),
            "add_admin": CommandIntent("admin", "user", "net localgroup administrators {username} /add", True, description="Add user to admin group"),
            "restart_service": CommandIntent("admin", "service", "net stop {service} && net start {service}", True, description="Restart Windows service"),
            "list_services": CommandIntent("admin", "service", "sc query", True, description="List Windows services"),
            
            # Security & Firewall
            "firewall_status": CommandIntent("security", "firewall", "netsh advfirewall show allprofiles", True, description="Check firewall status"),
            "block_program": CommandIntent("security", "firewall", "netsh advfirewall firewall add rule name=\"Block {program}\" dir=out program=\"{program_path}\" action=block", True, description="Block program in firewall"),
            "defender_scan": CommandIntent("security", "antivirus", "powershell Start-MpScan -ScanType QuickScan", True, description="Run Windows Defender scan"),
            
            # Utilities & Applications
            "open_app": CommandIntent("utility", "launch", "start {app_name}", description="Open application"),
            "shutdown": CommandIntent("utility", "power", "shutdown /s /t {seconds}", True, True, "Shutdown system"),
            "restart": CommandIntent("utility", "power", "shutdown /r /t {seconds}", True, True, "Restart system"),
            "lock_screen": CommandIntent("utility", "security", "rundll32.exe user32.dll,LockWorkStation", description="Lock workstation"),
            "screenshot": CommandIntent("utility", "capture", "powershell Add-Type -AssemblyName System.Windows.Forms;[System.Windows.Forms.SendKeys]::SendWait('%{PRTSC}')", description="Take screenshot"),
        }

    def setup_graph(self):
        """Setup LangGraph workflow with proper interrupt handling"""
        workflow = StateGraph(MarcusState)
        
        # Add nodes
        workflow.add_node("parse_input", self.parse_input_node)
        workflow.add_node("analyze_intent", self.analyze_intent_node)
        workflow.add_node("safety_check", self.safety_check_node)
        workflow.add_node("request_approval", self.request_approval_node)
        workflow.add_node("execute_command", self.execute_command_node)
        workflow.add_node("format_response", self.format_response_node)
        
        # Define edges with conditional logic
        workflow.add_edge(START, "parse_input")
        workflow.add_edge("parse_input", "analyze_intent")
        workflow.add_edge("analyze_intent", "safety_check")
        
        workflow.add_conditional_edges(
            "safety_check",
            self.safety_decision,
            {
                "requires_approval": "request_approval",
                "safe_to_execute": "execute_command",
                "unsafe": "format_response"
            }
        )
        
        workflow.add_conditional_edges(
            "request_approval",
            self.approval_decision,
            {
                "approved": "execute_command",
                "denied": "format_response"
            }
        )
        
        workflow.add_edge("execute_command", "format_response")
        workflow.add_edge("format_response", END)
        
        # Compile with memory checkpointing
        memory = MemorySaver()
        self.app = workflow.compile(checkpointer=memory)

    def parse_input_node(self, state: MarcusState) -> MarcusState:
        """Parse and clean user input"""
        user_input = state["user_input"].strip().lower()
        
        # Add to messages
        messages = state.get("messages", [])
        messages.append(HumanMessage(content=state["user_input"]))
        
        self.logger.info(f"User input: {state['user_input']}")
        
        return {
            **state,
            "messages": messages,
            "user_input": user_input
        }

    def analyze_intent_node(self, state: MarcusState) -> MarcusState:
        """Analyze user intent and map to commands"""
        user_input = state["user_input"]
        intent, command = self.extract_intent_and_command(user_input)
        
        return {
            **state,
            "intent": intent,
            "command": command
        }

    def safety_check_node(self, state: MarcusState) -> MarcusState:
        """Perform safety analysis on command"""
        command = state["command"]
        intent = state["intent"]
        
        if not command:
            return {
                **state,
                "is_safe": False,
                "requires_confirmation": False
            }
        
        # Check if command exists in mappings
        command_info = self.command_mappings.get(intent)
        if not command_info:
            return {
                **state,
                "is_safe": False,
                "requires_confirmation": False
            }
        
        requires_confirmation = (
            command_info.is_destructive or 
            command_info.requires_admin or
            any(dangerous in command.lower() for dangerous in ['del', 'format', 'shutdown', 'kill'])
        )
        
        is_safe = True  # Basic safety - can be enhanced
        
        return {
            **state,
            "is_safe": is_safe,
            "requires_confirmation": requires_confirmation
        }

    def request_approval_node(self, state: MarcusState) -> MarcusState:
        """Request user approval for dangerous commands"""
        command = state["command"]
        intent = state["intent"]
        
        # Mark as pending approval
        state["approval_pending"] = True
        
        approval_message = f"⚠️  Command requires approval:\nIntent: {intent}\nCommand: {command}\n\nApprove execution? (y/n): "
        
        if state.get("voice_enabled"):
            self.speak(f"Command {intent} requires your approval. Check the console.")
        
        print(approval_message)
        user_response = input().strip().lower()
        
        approved = user_response in ['y', 'yes', 'approve', '1']
        
        return {
            **state,
            "execution_approved": approved,
            "approval_pending": False
        }

    def execute_command_node(self, state: MarcusState) -> MarcusState:
        """Execute the approved command"""
        command = state["command"]
        intent = state["intent"]
        
        if not command:
            return {
                **state,
                "output": "❌ No valid command to execute"
            }
        
        try:
            # Log execution
            self.logger.info(f"Executing: {command}")
            
            # Execute command with proper privileges
            result = self.execute_windows_command(command)
            
            self.logger.info(f"Command output: {result[:200]}...")  # Log first 200 chars
            
            return {
                **state,
                "output": f"✅ Command executed successfully:\n{result}"
            }
            
        except Exception as e:
            error_msg = f"❌ Execution failed: {str(e)}"
            self.logger.error(error_msg)
            return {
                **state,
                "output": error_msg
            }

    def format_response_node(self, state: MarcusState) -> MarcusState:
        """Format final response to user"""
        output = state.get("output", "")
        
        if not state.get("is_safe", True):
            output = "❌ Command rejected for safety reasons"
        elif state.get("requires_confirmation") and not state.get("execution_approved"):
            output = "❌ Command execution was not approved"
        
        # Add to messages
        messages = state.get("messages", [])
        messages.append(AIMessage(content=output))
        
        # Speak response if voice enabled
        if state.get("voice_enabled"):
            clean_output = re.sub(r'[❌✅⚠️]', '', output).strip()
            if len(clean_output) < 200:  # Don't speak very long outputs
                self.speak(clean_output[:100])
        
        return {
            **state,
            "messages": messages,
            "output": output
        }

    def safety_decision(self, state: MarcusState) -> str:
        """Decide safety path"""
        if not state.get("is_safe", False):
            return "unsafe"
        elif state.get("requires_confirmation", False):
            return "requires_approval"
        else:
            return "safe_to_execute"

    def approval_decision(self, state: MarcusState) -> str:
        """Decide approval path"""
        return "approved" if state.get("execution_approved", False) else "denied"

    def extract_intent_and_command(self, user_input: str) -> Tuple[str, str]:
        """Extract intent and generate command from user input"""
        
        # Enhanced pattern matching with better parameter extraction
        intent_patterns = {
            # System monitoring
            r"(check|show|what.*is).*cpu|processor": ("check_cpu", "wmic cpu get loadpercentage /value"),
            r"(show|list|what.*are).*process": ("show_processes", "tasklist"),
            r"kill|terminate|stop.*chrome": ("kill_process", "taskkill /F /IM chrome.exe"),
            r"kill|terminate|stop.*(\w+\.exe|\w+)": ("kill_process", self._build_kill_command),
            r"(check|show).*memory|ram": ("memory_usage", "wmic OS get TotalVisibleMemorySize,FreePhysicalMemory /value"),
            r"(check|show).*disk|storage": ("disk_usage", "wmic logicaldisk get Size,FreeSpace,Caption"),
            r"battery.*report": ("battery_report", "powercfg /batteryreport"),
            
            # File operations
            r"create.*folder.*[\'\"](.+?)[\'\"]|mkdir.*[\'\"](.+?)[\'\"]": ("create_folder", self._build_mkdir_command),
            r"delete.*folder.*[\'\"](.+?)[\'\"]": ("delete_folder", self._build_rmdir_command),
            r"list.*files.*[\'\"](.+?)[\'\"]|dir.*[\'\"](.+?)[\'\"]": ("list_files", self._build_dir_command),
            r"list.*files|dir(?:\s+(.+?))?$": ("list_files", self._build_dir_command),
            r"find|search.*file.*[\'\"](.+?)[\'\"]": ("find_file", self._build_find_command),
            r"clean|delete.*temp": ("delete_temp", "del /q /f /s %temp%\\*"),
            
            # Network
            r"what.*ip|show.*ip|ip.*address": ("check_ip", "ipconfig"),
            r"ping.*[\'\"](.+?)[\'\"]|ping\s+(\S+)": ("ping_host", self._build_ping_command),
            r"(show|list).*port": ("list_ports", "netstat -ano"),
            r"disable.*wifi": ("wifi_disable", "netsh interface set interface \"Wi-Fi\" admin=disable"),
            r"enable.*wifi": ("wifi_enable", "netsh interface set interface \"Wi-Fi\" admin=enable"),
            
            # Applications
            r"open|start.*[\'\"](.+?)[\'\"]|open|start\s+(\w+)": ("open_app", self._build_start_command),
            r"shutdown|turn.*off": ("shutdown", "shutdown /s /t 10"),
            r"restart|reboot": ("restart", "shutdown /r /t 10"),
            r"lock.*screen|lock.*computer": ("lock_screen", "rundll32.exe user32.dll,LockWorkStation"),
            r"take.*screenshot": ("screenshot", "powershell Add-Type -AssemblyName System.Windows.Forms;[System.Windows.Forms.SendKeys]::SendWait('%{PRTSC}')"),
        }
        
        for pattern, (intent, command_template) in intent_patterns.items():
            match = re.search(pattern, user_input, re.IGNORECASE)
            if match:
                # Handle both string templates and callable functions
                if callable(command_template):
                    command = command_template(match)
                else:
                    command = command_template
                return intent, command
        
        return "", ""
    
    def _build_kill_command(self, match) -> str:
        """Build kill process command"""
        process = match.group(1)
        if '.exe' not in process:
            process += '.exe'
        return f"taskkill /F /IM {process}"
    
    def _build_mkdir_command(self, match) -> str:
        """Build mkdir command"""
        folder = match.group(1) or match.group(2)
        return f'mkdir "{folder}"'
    
    def _build_rmdir_command(self, match) -> str:
        """Build rmdir command"""
        folder = match.group(1)
        return f'rmdir /S /Q "{folder}"'
    
    def _build_dir_command(self, match) -> str:
        """Build dir command"""
        # Default path
        default_path = "C:\\"
        
        if match.group(1):
            path = match.group(1)
        elif match.group(2):
            path = match.group(2)
        else:
            path = default_path
            
        return f'dir "{path}"'
    
    def _build_find_command(self, match) -> str:
        """Build find file command"""
        filename = match.group(1)
        search_path = "C:\\"
        return f'dir /s /b {search_path}*{filename}*'
    
    def _build_ping_command(self, match) -> str:
        """Build ping command"""
        host = match.group(1) or match.group(2)
        return f"ping {host}"
    
    def _build_start_command(self, match) -> str:
        """Build start application command"""
        app = match.group(1) or match.group(2)
        return f"start {app}"

    def execute_windows_command(self, command: str) -> str:
        """Execute Windows command with proper error handling"""
        try:
            # Check if admin rights needed
            needs_admin = any(admin_cmd in command.lower() for admin_cmd in 
                            ['netsh', 'net user', 'schtasks', 'powercfg', 'sc '])
            
            if needs_admin and not self.is_admin():
                return self.run_as_admin(command)
            
            # Execute command
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=30
            )
            
            if result.returncode == 0:
                return result.stdout or "Command executed successfully"
            else:
                return f"Error: {result.stderr}"
                
        except subprocess.TimeoutExpired:
            return "Error: Command timed out"
        except Exception as e:
            return f"Error: {str(e)}"

    def run_as_admin(self, command: str) -> str:
        """Run command with administrator privileges"""
        try:
            if ctypes.windll.shell32.IsUserAnAdmin():
                result = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=30)
                return result.stdout or result.stderr
            else:
                # For non-admin users, show instruction
                return f"⚠️ Command requires administrator privileges: {command}\nPlease run Marcus as administrator or manually execute the command."
        except Exception as e:
            return f"Admin execution failed: {e}"

    @staticmethod
    def is_admin() -> bool:
        """Check if running with admin privileges"""
        try:
            return ctypes.windll.shell32.IsUserAnAdmin()
        except:
            return False

    def listen_for_voice(self) -> Optional[str]:
        """Listen for voice input"""
        if not self.voice_enabled:
            return None
        
        try:
            with self.microphone as source:
                print("🎤 Listening... (Say 'Marcus' to activate)")
                # Use shorter timeout to make it more responsive
                audio = self.recognizer.listen(source, timeout=2, phrase_time_limit=5)
            
            # Use speech recognition (try multiple services)
            try:
                # Try Google first (most reliable)
                text = self.recognizer.recognize_google(audio)
            except:
                try:
                    # Fallback to Sphinx (offline)
                    text = self.recognizer.recognize_sphinx(audio)
                except:
                    return None
            
            return text.lower()
            
        except sr.WaitTimeoutError:
            return None
        except sr.UnknownValueError:
            return None
        except Exception as e:
            if "timeout" not in str(e).lower():  # Don't log timeout errors
                self.logger.error(f"Voice recognition error: {e}")
            return None

    def speak(self, text: str):
        """Convert text to speech using Windows SAPI"""
        if self.voice_enabled:
            try:
                # Clean text for TTS
                clean_text = re.sub(r'[^\w\s.,!?-]', '', text)
                self.tts_engine.say(clean_text[:200])  # Limit length
                self.tts_engine.runAndWait()
            except Exception as e:
                self.logger.error(f"TTS error: {e}")

    async def process_user_input(self, user_input: str) -> str:
        """Main processing function using LangGraph"""
        
        config = {"configurable": {"thread_id": "marcus_session"}}
        
        initial_state = MarcusState(
            messages=[],
            user_input=user_input,
            intent="",
            command="",
            requires_confirmation=False,
            is_safe=True,
            execution_approved=False,
            output="",
            voice_enabled=self.voice_enabled,
            approval_pending=False
        )
        
        try:
            # Run the graph
            final_state = await self.app.ainvoke(initial_state, config=config)
            return final_state["output"]
            
        except Exception as e:
            error_msg = f"Processing error: {str(e)}"
            self.logger.error(error_msg)
            return error_msg

    def run_interactive_mode(self):
        """Run Marcus in interactive mode"""
        print("🤖 Marcus CLI Companion initialized")
        print("💡 Say 'Marcus' followed by your command, or type directly")
        print("📝 Type 'quit' to exit")
        print("🔒 Admin commands will request elevation")
        print("⚠️  Destructive commands will ask for confirmation\n")
        
        if self.voice_enabled:
            self.speak("Marcus is ready. How can I help you?")
        else:
            print("🔇 Voice features disabled\n")
        
        while True:
            try:
                user_input = ""
                
                # Listen for voice activation or text input
                if self.voice_enabled:
                    print("🎤 Listening for 'Marcus' or type command...", end=" ", flush=True)
                    
                    # Try voice first with short timeout
                    voice_input = self.listen_for_voice()
                    if voice_input and "marcus" in voice_input:
                        print(f"\n🎤 Voice: {voice_input}")
                        user_input = voice_input.replace("marcus", "").strip()
                    else:
                        # Fall back to text input
                        user_input = input("\n💬 Command: ").strip()
                else:
                    user_input = input("💬 Command: ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'bye', 'stop']:
                    print("👋 Goodbye!")
                    if self.voice_enabled:
                        self.speak("Goodbye!")
                    break
                
                if user_input:
                    print(f"\n⚙️ Processing: {user_input}")
                    
                    # Process with LangGraph
                    result = asyncio.run(self.process_user_input(user_input))
                    print(f"\n{result}\n")
                    print("-" * 60)
                
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
                self.logger.error(f"Interactive mode error: {e}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Marcus - Agentic Windows CLI Companion")
    parser.add_argument("--no-voice", action="store_true", help="Disable voice features")
    parser.add_argument("--model", default="llama2", help="Ollama model name")
    parser.add_argument("--no-ollama", action="store_true", help="Disable Ollama LLM")
    parser.add_argument("--command", help="Execute single command and exit")
    
    args = parser.parse_args()
    
    # Initialize Marcus
    marcus = MarcusAgent(
        model_name=args.model,
        voice_enabled=not args.no_voice,
        use_ollama=not args.no_ollama
    )
    
    # Single command mode
    if args.command:
        result = asyncio.run(marcus.process_user_input(args.command))
        print(result)
    else:
        # Interactive mode
        marcus.run_interactive_mode()