import os
import subprocess
import json
import platform
import asyncio
from typing import Dict, List, Optional, Any, TypedDict, Annotated
from enum import Enum
import httpx
from pydantic import BaseModel, Field, validator
import sys
import re
from datetime import datetime

# LangGraph imports
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

# Pydantic Models for Command Validation and Cleanup
class CommandCategory(str, Enum):
    FILE_OPERATIONS = "file_operations"
    NAVIGATION = "navigation"
    SYSTEM_INFO = "system_info"
    NETWORK = "network"
    TEXT_PROCESSING = "text_processing"
    PROCESS_MANAGEMENT = "process_management"
    SEARCH = "search"
    SYSTEM_CONTROL = "system_control"  # Added for shutdown/reboot
    UNKNOWN = "unknown"

class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

class CleanedCommand(BaseModel):
    """Pydantic model to clean and validate extracted commands"""
    has_command: bool = Field(..., description="Whether response contains executable command")
    raw_command: Optional[str] = Field(None, description="Raw command from AI response")
    cleaned_command: Optional[str] = Field(None, description="Cleaned and validated command")
    description: str = Field(..., description="What the command does")
    category: CommandCategory = Field(CommandCategory.UNKNOWN, description="Command category")
    risk_level: RiskLevel = Field(RiskLevel.LOW, description="Risk assessment")
    execution_method: str = Field("subprocess", description="os.system or subprocess")
    requires_sudo: bool = Field(False, description="Whether command needs sudo")
    
    @validator('cleaned_command')
    def clean_and_validate_command(cls, v, values):
        """Clean up the command and validate it"""
        if v is None:
            return v
            
        # Remove common markdown artifacts
        v = v.strip('`').strip()
        
        # Remove leading/trailing spaces
        v = v.strip()
        
        # Basic validation - no empty commands
        if not v:
            return None
            
        return v
    
    @validator('execution_method')
    def determine_execution_method(cls, v, values):
        """Determine best execution method based on command"""
        command = values.get('cleaned_command', '')
        if not command:
            return 'subprocess'
        
        # Use subprocess for complex commands with pipes, redirects
        if any(char in command for char in ['|', '>', '<', '&&', '||', ';']):
            return 'os.system'
        
        # Use subprocess for simple commands (safer)
        return 'subprocess'

# LangGraph State
class CommandExecutionState(TypedDict):
    user_query: str
    ollama_response: str
    cleaned_command: Optional[CleanedCommand]
    user_approval: Optional[bool]
    execution_result: Optional[Dict[str, Any]]
    conversation_history: List[Dict[str, str]]

class OllamaCommandExecutor:
    def __init__(self, model_name: str = "llama3.2:1b", ollama_url: str = "http://localhost:11434"):
        self.model_name = model_name
        self.ollama_url = ollama_url
        self.system = platform.system().lower()
        self.client = httpx.AsyncClient(timeout=120.0)
        
        # Initialize LangGraph workflow
        self.memory = MemorySaver()
        self.app = self._build_workflow()
        self.config = {"configurable": {"thread_id": "command_executor"}}
    
    def _build_workflow(self) -> StateGraph:
        """Build the command execution workflow"""
        workflow = StateGraph(CommandExecutionState)
        
        # Add nodes
        workflow.add_node("get_ollama_response", self.get_ollama_response)
        workflow.add_node("clean_and_validate", self.clean_and_validate_command)
        workflow.add_node("request_user_confirmation", self.request_user_confirmation)
        workflow.add_node("execute_with_os_subprocess", self.execute_with_os_subprocess)
        workflow.add_node("display_results", self.display_execution_results)
        
        # Build workflow edges
        workflow.add_edge(START, "get_ollama_response")
        workflow.add_edge("get_ollama_response", "clean_and_validate")
        
        # Conditional: execute if command found, otherwise end
        workflow.add_conditional_edges(
            "clean_and_validate",
            self.should_request_confirmation,
            {
                "confirm": "request_user_confirmation",
                "no_command": END
            }
        )
        
        # Conditional: execute if approved, otherwise display cancellation
        workflow.add_conditional_edges(
            "request_user_confirmation", 
            self.check_user_decision,
            {
                "execute": "execute_with_os_subprocess",
                "cancel": "display_results"
            }
        )
        
        workflow.add_edge("execute_with_os_subprocess", "display_results")
        workflow.add_edge("display_results", END)
        
        # Compile with interrupt before confirmation
        return workflow.compile(
            checkpointer=self.memory,
            interrupt_before=["request_user_confirmation"]
        )
    
    async def get_ollama_response(self, state: CommandExecutionState) -> CommandExecutionState:
        """Get AI response from Ollama with command suggestions"""
        system_prompt = f"""You are a helpful CLI assistant for {self.system} systems.

When users ask for help with tasks, provide:
1. A friendly explanation of what they want to do
2. The appropriate CLI command in backticks like `command here`
3. Brief explanation of what the command does

Examples:
- User: "How do I list files?" → Response: "You can list files using `ls -la` which shows..."
- User: "Shutdown my computer" → Response: "To shutdown immediately use `shutdown /s /t 0` on Windows or `sudo shutdown -h now` on Linux..."
- User: "Find large files" → Response: "To find large files use `find . -type f -size +100M` which searches..."

Always include the actual executable command in backticks."""
        
        try:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": state["user_query"]}
            ]
            
            # Add conversation history
            for msg in state.get("conversation_history", []):
                messages.append(msg)
            
            payload = {
                "model": self.model_name,
                "messages": messages,
                "stream": False,
                "options": {"temperature": 0.7}
            }
            
            print("🤖 Getting AI response...")
            response = await self.client.post(f"{self.ollama_url}/api/chat", json=payload)
            
            if response.status_code == 200:
                result = response.json()
                ollama_response = result.get("message", {}).get("content", "")
                print(f"\n🤖 AI Response: {ollama_response}")
            else:
                ollama_response = f"❌ Ollama API Error: {response.status_code}"
            
            return {**state, "ollama_response": ollama_response}
            
        except Exception as e:
            return {**state, "ollama_response": f"❌ Error: {str(e)}"}
    
    async def clean_and_validate_command(self, state: CommandExecutionState) -> CommandExecutionState:
        """Use Pydantic to clean and validate extracted commands"""
        ollama_response = state["ollama_response"]
        
        # Extract command using regex (look for backticks)
        command_matches = re.findall(r'`([^`]+)`', ollama_response)
        
        if not command_matches:
            # No command found
            cleaned_command = CleanedCommand(
                has_command=False,
                description="No executable command found in response",
                category=CommandCategory.UNKNOWN,
                risk_level=RiskLevel.LOW
            )
        else:
            raw_command = command_matches[0].strip()
            
            # Assess risk and category
            risk_level = self._assess_command_risk(raw_command)
            category = self._categorize_command(raw_command)
            requires_sudo = 'sudo' in raw_command.lower()
            
            # Create Pydantic model (auto-cleans via validators)
            cleaned_command = CleanedCommand(
                has_command=True,
                raw_command=raw_command,
                cleaned_command=raw_command,  # Will be cleaned by validator
                description=f"Extracted: {raw_command}",
                category=category,
                risk_level=risk_level,
                requires_sudo=requires_sudo
            )
        
        print(f"\n🔍 Command Analysis:")
        print(f"   Found Command: {cleaned_command.has_command}")
        if cleaned_command.has_command:
            print(f"   Raw: {cleaned_command.raw_command}")
            print(f"   Cleaned: {cleaned_command.cleaned_command}")
            print(f"   Category: {cleaned_command.category.value}")
            print(f"   Risk: {self._get_risk_emoji(cleaned_command.risk_level)} {cleaned_command.risk_level.value}")
            print(f"   Method: {cleaned_command.execution_method}")
        
        return {**state, "cleaned_command": cleaned_command}
    
    def should_request_confirmation(self, state: CommandExecutionState) -> str:
        """Decide whether to request confirmation"""
        cleaned_command = state.get("cleaned_command")
        if cleaned_command and cleaned_command.has_command:
            return "confirm"
        return "no_command"
    
    async def request_user_confirmation(self, state: CommandExecutionState) -> CommandExecutionState:
        """Display command details and request user confirmation"""
        cleaned_command = state["cleaned_command"]
        
        print(f"\n{'='*70}")
        print(f"🚀 COMMAND EXECUTION REQUEST")
        print(f"{'='*70}")
        print(f"Command: {cleaned_command.cleaned_command}")
        print(f"Category: {cleaned_command.category.value}")
        print(f"Risk Level: {self._get_risk_emoji(cleaned_command.risk_level)} {cleaned_command.risk_level.value.upper()}")
        print(f"Execution Method: {cleaned_command.execution_method}")
        print(f"Requires Sudo: {'Yes' if cleaned_command.requires_sudo else 'No'}")
        
        # Risk-specific warnings
        if cleaned_command.risk_level == RiskLevel.CRITICAL:
            print(f"\n🚨 CRITICAL WARNING!")
            print(f"This command can cause PERMANENT SYSTEM DAMAGE!")
            print(f"Examples: System shutdown, disk formatting, deleting system files")
            print(f"Type 'EXECUTE CRITICAL COMMAND' to proceed")
            
        elif cleaned_command.risk_level == RiskLevel.HIGH:
            print(f"\n⚠️  HIGH RISK WARNING!")
            print(f"This command may modify or delete important data!")
            print(f"Type 'CONFIRM HIGH RISK' to proceed")
            
        elif cleaned_command.risk_level == RiskLevel.MEDIUM:
            print(f"\n⚡ Medium Risk Command")
            print(f"This command will modify files or system state")
            print(f"Type 'yes' or 'y' to execute")
            
        else:
            print(f"\n✅ Low Risk Command")
            print(f"Type 'yes' or 'y' to execute, 'no' or 'n' to cancel")
        
        print(f"{'='*70}")
        print("⏳ Waiting for your confirmation...")
        
        return {**state, "user_approval": None}
    
    def check_user_decision(self, state: CommandExecutionState) -> str:
        """Check if user approved command execution"""
        approval = state.get("user_approval")
        if approval is True:
            return "execute"
        else:
            return "cancel"
    
    async def execute_with_os_subprocess(self, state: CommandExecutionState) -> CommandExecutionState:
        """Execute command using os.system() or subprocess based on Pydantic model"""
        cleaned_command = state["cleaned_command"]
        command = cleaned_command.cleaned_command
        
        print(f"\n🔄 Executing command using {cleaned_command.execution_method}...")
        
        try:
            if cleaned_command.execution_method == "os.system":
                # Use os.system for complex shell commands
                print(f"   Using os.system('{command}')")
                exit_code = os.system(command)
                
                execution_result = {
                    "method": "os.system",
                    "success": exit_code == 0,
                    "exit_code": exit_code,
                    "command": command
                }
                
            else:
                # Use subprocess for simple commands (safer)
                print(f"   Using subprocess.run(['{command}'])")
                
                # Split command for subprocess
                cmd_parts = command.split()
                result = subprocess.run(
                    cmd_parts,
                    capture_output=True,
                    text=True,
                    timeout=60
                )
                
                execution_result = {
                    "method": "subprocess.run",
                    "success": result.returncode == 0,
                    "exit_code": result.returncode,
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                    "command": command
                }
                
        except subprocess.TimeoutExpired:
            execution_result = {
                "method": cleaned_command.execution_method,
                "success": False,
                "error": "Command timed out after 60 seconds",
                "command": command
            }
        except Exception as e:
            execution_result = {
                "method": cleaned_command.execution_method,
                "success": False,
                "error": str(e),
                "command": command
            }
        
        return {**state, "execution_result": execution_result}
    
    async def display_execution_results(self, state: CommandExecutionState) -> CommandExecutionState:
        """Display command execution results"""
        if state.get("user_approval") is False:
            print("\n❌ Command execution CANCELLED by user")
            return state
        
        result = state.get("execution_result")
        if not result:
            print("\n❌ No execution result available")
            return state
        
        print(f"\n{'='*70}")
        print(f"📊 EXECUTION RESULTS")
        print(f"{'='*70}")
        print(f"Command: {result['command']}")
        print(f"Method: {result['method']}")
        print(f"Status: {'✅ SUCCESS' if result['success'] else '❌ FAILED'}")
        print(f"Exit Code: {result.get('exit_code', 'N/A')}")
        
        if result.get("stdout"):
            print(f"\n📋 Output:")
            print(result["stdout"])
        
        if result.get("stderr"):
            print(f"\n⚠️ Errors:")
            print(result["stderr"])
        
        if result.get("error"):
            print(f"\n💥 Exception:")
            print(result["error"])
        
        print(f"{'='*70}")
        return state
    
    def _assess_command_risk(self, command: str) -> RiskLevel:
        """Assess risk level of command"""
        cmd_lower = command.lower()
        
        # Critical: System control, destructive operations
        critical_patterns = [
            r'shutdown', r'reboot', r'halt', r'poweroff',
            r'rm\s+-rf\s+/', r'format', r'fdisk', r'mkfs',
            r'dd\s+if=/dev/zero', r'>/dev/sd', r'del\s+/[fqs]\s*c:'
        ]
        
        # High: File deletion, permission changes
        high_patterns = [
            r'rm\s+-rf', r'del\s+/[fqs]', r'chmod\s+777', r'chown',
            r'killall', r'pkill\s+-9', r'truncate', r'shred'
        ]
        
        # Medium: File operations, process management
        medium_patterns = [
            r'rm\s+', r'del\s+', r'mv\s+', r'cp\s+', r'mkdir',
            r'kill\s+', r'chmod', r'wget', r'curl.*-o'
        ]
        
        for pattern in critical_patterns:
            if re.search(pattern, cmd_lower):
                return RiskLevel.CRITICAL
        
        for pattern in high_patterns:
            if re.search(pattern, cmd_lower):
                return RiskLevel.HIGH
        
        for pattern in medium_patterns:
            if re.search(pattern, cmd_lower):
                return RiskLevel.MEDIUM
        
        return RiskLevel.LOW
    
    def _categorize_command(self, command: str) -> CommandCategory:
        """Categorize command type"""
        cmd_lower = command.lower()
        
        if any(keyword in cmd_lower for keyword in ['shutdown', 'reboot', 'halt', 'poweroff']):
            return CommandCategory.SYSTEM_CONTROL
        elif any(keyword in cmd_lower for keyword in ['ls', 'dir', 'find', 'locate', 'grep']):
            return CommandCategory.SEARCH
        elif any(keyword in cmd_lower for keyword in ['cd', 'pwd', 'pushd', 'popd']):
            return CommandCategory.NAVIGATION
        elif any(keyword in cmd_lower for keyword in ['cp', 'mv', 'rm', 'mkdir', 'del']):
            return CommandCategory.FILE_OPERATIONS
        elif any(keyword in cmd_lower for keyword in ['ps', 'top', 'kill', 'tasklist']):
            return CommandCategory.PROCESS_MANAGEMENT
        elif any(keyword in cmd_lower for keyword in ['ping', 'curl', 'wget', 'netstat']):
            return CommandCategory.NETWORK
        elif any(keyword in cmd_lower for keyword in ['cat', 'head', 'tail', 'more', 'less']):
            return CommandCategory.TEXT_PROCESSING
        elif any(keyword in cmd_lower for keyword in ['uname', 'whoami', 'date', 'uptime']):
            return CommandCategory.SYSTEM_INFO
        else:
            return CommandCategory.UNKNOWN
    
    def _get_risk_emoji(self, risk_level: RiskLevel) -> str:
        """Get emoji for risk level"""
        return {
            RiskLevel.LOW: "🟢",
            RiskLevel.MEDIUM: "🟡", 
            RiskLevel.HIGH: "🟠",
            RiskLevel.CRITICAL: "🔴"
        }.get(risk_level, "⚪")
    
    async def process_query(self, user_query: str):
        """Process user query through the complete workflow"""
        initial_state = {
            "user_query": user_query,
            "ollama_response": "",
            "cleaned_command": None,
            "user_approval": None,
            "execution_result": None,
            "conversation_history": []
        }
        
        # Run workflow (will interrupt at confirmation)
        result = await self.app.ainvoke(initial_state, self.config)
        return result
    
    async def provide_confirmation(self, user_input: str):
        """Handle user confirmation during workflow interrupt"""
        current_state = self.app.get_state(self.config)
        
        if not current_state or not current_state.values:
            print("❌ No pending command confirmation")
            return
        
        cleaned_command = current_state.values.get("cleaned_command")
        if not cleaned_command:
            print("❌ No command awaiting confirmation")
            return
        
        # Parse confirmation based on risk level
        user_input = user_input.strip().lower()
        
        if cleaned_command.risk_level == RiskLevel.CRITICAL:
            approved = user_input == "execute critical command"
        elif cleaned_command.risk_level == RiskLevel.HIGH:
            approved = user_input == "confirm high risk"
        else:
            approved = user_input in ['yes', 'y']
        
        # Update state and continue workflow
        updated_state = {**current_state.values, "user_approval": approved}
        
        # Continue execution
        result = await self.app.ainvoke(None, self.config, input=updated_state)
        return result
    
    async def check_ollama_status(self) -> bool:
        """Verify Ollama connection"""
        try:
            response = await self.client.get(f"{self.ollama_url}/api/tags")
            if response.status_code != 200:
                return False
            
            models = response.json().get("models", [])
            return any(self.model_name in model["name"] for model in models)
            
        except Exception:
            return False

async def main():
    print("🚀 Ollama Command Executor with os.system() & subprocess")
    print("=" * 60)
    
    executor = OllamaCommandExecutor()
    
    # Check Ollama
    print("🔗 Checking Ollama connection...")
    if not await executor.check_ollama_status():
        print("❌ Ollama not available. Please ensure:")
        print("   1. ollama serve")
        print("   2. ollama pull llama3.2:1b")
        sys.exit(1)
    
    print("✅ Ollama connected!")
    print("\n💬 Ask me to help with system tasks!")
    print("Examples:")
    print("  - 'List all files in current directory'")
    print("  - 'Show system information'") 
    print("  - 'Shutdown my computer'")
    print("  - 'Find large files'")
    print("\nType 'quit' to exit\n")
    
    while True:
        try:
            user_input = input("🎯 Your Query: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'bye']:
                print("👋 Goodbye!")
                break
            
            if not user_input:
                continue
            
            # Check if we have pending confirmation
            current_state = executor.app.get_state(executor.config)
            if current_state and current_state.values.get("cleaned_command") and current_state.values.get("user_approval") is None:
                # Handle confirmation
                await executor.provide_confirmation(user_input)
            else:
                # Process new query
                await executor.process_query(user_input)
            
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")
    
    await executor.client.aclose()

if __name__ == "__main__":
    print("📦 Required: pip install langgraph langchain-core httpx pydantic")
    print()
    asyncio.run(main())