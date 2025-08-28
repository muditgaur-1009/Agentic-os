import subprocess
import json
import platform
import asyncio
import os
import sys
import ctypes
from typing import Dict, List, Optional, Any, Annotated
from enum import Enum
import httpx
from pydantic import BaseModel, Field
from datetime import datetime
import re

# LangGraph imports
from langgraph.graph import StateGraph, END
from langgraph.graph.message import AnyMessage, add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

# Pydantic Models
class CommandCategory(str, Enum):
    FILE_OPERATIONS = "file_operations"
    NAVIGATION = "navigation"
    SYSTEM_INFO = "system_info"
    NETWORK = "network"
    TEXT_PROCESSING = "text_processing"
    PROCESS_MANAGEMENT = "process_management"
    SEARCH = "search"
    ADMIN_OPERATIONS = "admin_operations"
    UNKNOWN = "unknown"

class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

class AgentState(BaseModel):
    """State model for LangGraph agent"""
    messages: Annotated[List[AnyMessage], add_messages]
    user_input: str = ""
    current_task: str = ""
    proposed_command: str = ""
    command_reasoning: str = ""
    risk_level: RiskLevel = RiskLevel.LOW
    category: CommandCategory = CommandCategory.UNKNOWN
    user_permission: Optional[bool] = None
    execution_result: Optional[str] = None
    needs_admin: bool = False
    context: Dict[str, Any] = Field(default_factory=dict)

class CommandAnalysis(BaseModel):
    """Analysis of a proposed command"""
    command: str
    description: str
    category: CommandCategory
    risk_level: RiskLevel
    needs_admin: bool
    reasoning: str
    alternatives: List[str] = Field(default_factory=list)

class ReActCLIAgent:
    def __init__(self, model_name: str = "llama3.1", ollama_url: str = "http://localhost:11434"):
        self.model_name = model_name
        self.ollama_url = ollama_url
        self.system = platform.system().lower()
        self.client = httpx.AsyncClient(timeout=120.0)
        self.is_admin = self._check_admin_privileges()
        
        # Initialize LangGraph
        self.memory = MemorySaver()
        self.graph = self._create_agent_graph()
        
        # Admin command patterns
        self.admin_patterns = [
            r'sudo\s+', r'runas\s+', r'net\s+user', r'sc\s+', r'systemctl\s+',
            r'service\s+', r'chkconfig\s+', r'reg\s+add', r'reg\s+delete',
            r'gpedit', r'secpol', r'lusrmgr', r'compmgmt', r'mount\s+',
            r'umount\s+', r'fsck\s+', r'fdisk\s+', r'parted\s+'
        ]

    def _check_admin_privileges(self) -> bool:
        """Check if running with administrator privileges"""
        try:
            if self.system == "windows":
                return ctypes.windll.shell32.IsUserAnAdmin()
            else:
                return os.getuid() == 0
        except:
            return False

    def _create_agent_graph(self) -> StateGraph:
        """Create the LangGraph ReAct agent"""
        workflow = StateGraph(AgentState)
        
        # Define nodes
        workflow.add_node("understand_request", self.understand_request)
        workflow.add_node("analyze_task", self.analyze_task)
        workflow.add_node("propose_command", self.propose_command)
        workflow.add_node("request_permission", self.request_permission)
        workflow.add_node("execute_command", self.execute_command)
        workflow.add_node("reflect_and_respond", self.reflect_and_respond)
        
        # Define edges
        workflow.set_entry_point("understand_request")
        
        workflow.add_edge("understand_request", "analyze_task")
        workflow.add_edge("analyze_task", "propose_command")
        workflow.add_edge("propose_command", "request_permission")
        
        # Conditional edge based on permission
        workflow.add_conditional_edges(
            "request_permission",
            self.permission_router,
            {
                "execute": "execute_command",
                "deny": "reflect_and_respond",
            }
        )
        
        workflow.add_edge("execute_command", "reflect_and_respond")
        workflow.add_edge("reflect_and_respond", END)
        
        return workflow.compile(checkpointer=self.memory)

    async def understand_request(self, state: AgentState) -> AgentState:
        """Node: Understand user request using Ollama"""
        print("🧠 Understanding your request...")
        
        understanding_prompt = f"""
You are a CLI assistant agent. Analyze this user request and understand what they want to accomplish:

User Input: "{state.user_input}"

Respond with a clear understanding of:
1. What the user wants to do
2. What type of task this is
3. Any specific requirements or constraints

Be conversational and show that you understand their intent.
"""
        
        response = await self._chat_with_ollama(understanding_prompt, [])
        
        state.current_task = response
        state.messages.append({"role": "assistant", "content": f"🤔 I understand you want to: {response}"})
        
        return state

    async def analyze_task(self, state: AgentState) -> AgentState:
        """Node: Analyze the task and determine approach"""
        print("🔍 Analyzing the task...")
        
        analysis_prompt = f"""
Task to analyze: {state.current_task}
User input: {state.user_input}
System: {self.system}

Analyze this task and determine:
1. What category of operation this is
2. What level of system access is needed
3. Any potential risks or considerations
4. The best approach to accomplish this

Think step by step about the requirements.
"""
        
        analysis = await self._chat_with_ollama(analysis_prompt, [])
        
        state.context["analysis"] = analysis
        print(f"📋 Analysis: {analysis}")
        
        return state

    async def propose_command(self, state: AgentState) -> AgentState:
        """Node: Propose specific CLI command"""
        print("⚙️ Proposing command solution...")
        
        command_prompt = f"""
Based on this analysis: {state.context.get('analysis', '')}
User wants to: {state.current_task}
System: {self.system}

Propose a specific CLI command to accomplish this task.

Respond with JSON in this format:
{{
    "command": "the exact CLI command",
    "description": "what this command does",
    "category": "file_operations|navigation|system_info|network|text_processing|process_management|search|admin_operations|unknown",
    "risk_level": "low|medium|high|critical",
    "needs_admin": boolean,
    "reasoning": "why this command is appropriate",
    "alternatives": ["alternative1", "alternative2"]
}}

Consider:
- Safety and risk level
- Whether admin privileges are needed
- Platform-specific commands for {self.system}
- Best practices
"""
        
        try:
            response = await self._chat_with_ollama(command_prompt, [], format_json=True)
            command_data = json.loads(response)
            
            analysis = CommandAnalysis(**command_data)
            
            state.proposed_command = analysis.command
            state.command_reasoning = analysis.reasoning
            state.risk_level = analysis.risk_level
            state.category = analysis.category
            state.needs_admin = analysis.needs_admin
            state.context["alternatives"] = analysis.alternatives
            
            print(f"💡 Proposed command: {analysis.command}")
            print(f"📝 Reasoning: {analysis.reasoning}")
            
        except Exception as e:
            print(f"❌ Error proposing command: {e}")
            state.proposed_command = ""
            state.command_reasoning = "Failed to generate command"
            
        return state

    async def request_permission(self, state: AgentState) -> AgentState:
        """Node: Request user permission with detailed info"""
        if not state.proposed_command:
            state.user_permission = False
            return state
            
        print(f"\n{'='*70}")
        print("🚨 COMMAND EXECUTION REQUEST")
        print(f"{'='*70}")
        print(f"📋 Task: {state.current_task}")
        print(f"💻 Proposed Command: {state.proposed_command}")
        print(f"📝 Description: {state.command_reasoning}")
        print(f"📁 Category: {state.category.value}")
        print(f"🎯 Risk Level: {self._get_risk_emoji(state.risk_level)} {state.risk_level.value.upper()}")
        
        if state.needs_admin:
            if self.is_admin:
                print("🔐 Admin Rights: ✅ Available")
            else:
                print("🔐 Admin Rights: ❌ Required but not available")
                print("⚠️  This command needs administrator privileges!")
        
        if state.context.get("alternatives"):
            print(f"🔄 Alternatives: {', '.join(state.context['alternatives'])}")
        
        print(f"{'='*70}")
        
        # Risk-based permission request
        permission = await self._get_user_permission(state.risk_level, state.needs_admin)
        state.user_permission = permission
        
        return state

    def permission_router(self, state: AgentState) -> str:
        """Route based on user permission"""
        return "execute" if state.user_permission else "deny"

    async def execute_command(self, state: AgentState) -> AgentState:
        """Node: Execute the approved command"""
        print("🔄 Executing command...")
        
        try:
            # Prepare command for execution
            command = state.proposed_command
            
            # Add admin privileges if needed and available
            if state.needs_admin:
                if self.system == "windows":
                    if not self.is_admin:
                        print("⚠️  Attempting to elevate privileges...")
                        # On Windows, we'd need to restart with elevated privileges
                        command = f'powershell -Command "Start-Process cmd -ArgumentList \'/c {command}\' -Verb RunAs"'
                else:
                    if not self.is_admin:
                        command = f"sudo {command}"
            
            # Execute command
            result = await self._execute_system_command(command)
            
            state.execution_result = result
            
            if result.get("success"):
                print("✅ Command executed successfully!")
                if result.get("stdout"):
                    print(f"📋 Output:\n{result['stdout']}")
            else:
                print("❌ Command execution failed!")
                if result.get("error"):
                    print(f"Error: {result['error']}")
                if result.get("stderr"):
                    print(f"Details: {result['stderr']}")
                    
        except Exception as e:
            state.execution_result = {"success": False, "error": str(e)}
            print(f"❌ Execution error: {e}")
        
        return state

    async def reflect_and_respond(self, state: AgentState) -> AgentState:
        """Node: Reflect on results and provide final response"""
        print("🤔 Reflecting on the results...")
        
        if state.user_permission == False:
            response = "I understand you decided not to execute the command. That's perfectly fine! Is there anything else I can help you with, or would you like me to suggest alternative approaches?"
        elif state.execution_result:
            if state.execution_result.get("success"):
                response = f"Great! I successfully executed the command. The task '{state.current_task}' has been completed. Is there anything else you'd like me to help you with?"
            else:
                error = state.execution_result.get("error", "Unknown error")
                response = f"I encountered an issue while executing the command: {error}. Would you like me to suggest an alternative approach or help troubleshoot this?"
        else:
            response = "I wasn't able to complete the task as requested. Let me know if you'd like to try a different approach!"
        
        state.messages.append({"role": "assistant", "content": response})
        print(f"\n🤖 {response}")
        
        return state

    async def _chat_with_ollama(self, prompt: str, messages: List[Dict] = None, format_json: bool = False) -> str:
        """Chat with Ollama"""
        try:
            if messages is None:
                messages = []
            
            messages.append({"role": "user", "content": prompt})
            
            payload = {
                "model": self.model_name,
                "messages": messages,
                "stream": False,
                "options": {"temperature": 0.3}
            }
            
            if format_json:
                payload["format"] = "json"
            
            response = await self.client.post(f"{self.ollama_url}/api/chat", json=payload)
            
            if response.status_code == 200:
                result = response.json()
                return result.get("message", {}).get("content", "")
            else:
                return f"Error: HTTP {response.status_code}"
                
        except Exception as e:
            return f"Error: {str(e)}"

    async def _get_user_permission(self, risk_level: RiskLevel, needs_admin: bool) -> bool:
        """Get user permission based on risk level"""
        if risk_level == RiskLevel.CRITICAL:
            print("\n🚨 CRITICAL RISK COMMAND!")
            print("This command could cause irreversible system damage!")
            response = input("Type 'I ACCEPT FULL RESPONSIBILITY' to proceed: ")
            return response == "I ACCEPT FULL RESPONSIBILITY"
            
        elif risk_level == RiskLevel.HIGH:
            print("\n⚠️  HIGH RISK COMMAND!")
            response = input("Type 'CONFIRM HIGH RISK' to proceed or 'n' to cancel: ")
            return response == "CONFIRM HIGH RISK"
            
        elif needs_admin:
            print("\n🔐 ADMIN PRIVILEGES REQUIRED")
            response = input("Type 'GRANT ADMIN ACCESS' to proceed or 'n' to cancel: ")
            return response == "GRANT ADMIN ACCESS"
            
        else:
            response = input("\nExecute this command? (y/yes/n/no): ").lower()
            return response in ['y', 'yes']

    async def _execute_system_command(self, command: str) -> Dict[str, Any]:
        """Execute system command with proper handling"""
        try:
            # Special handling for Windows admin commands
            if self.system == "windows" and "Start-Process" in command:
                # For elevated commands on Windows, we can't capture output easily
                result = subprocess.run(command, shell=True, capture_output=False)
                return {
                    "success": result.returncode == 0,
                    "stdout": "Command executed with elevated privileges",
                    "stderr": "",
                    "return_code": result.returncode
                }
            else:
                result = subprocess.run(
                    command,
                    shell=True,
                    capture_output=True,
                    text=True,
                    timeout=120
                )
                
                return {
                    "success": result.returncode == 0,
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                    "return_code": result.returncode
                }
                
        except subprocess.TimeoutExpired:
            return {"success": False, "error": "Command timed out after 120 seconds"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def _get_risk_emoji(self, risk_level: RiskLevel) -> str:
        """Get emoji for risk level"""
        return {
            RiskLevel.LOW: "🟢",
            RiskLevel.MEDIUM: "🟡",
            RiskLevel.HIGH: "🟠",
            RiskLevel.CRITICAL: "🔴"
        }.get(risk_level, "⚪")

    async def check_ollama_connection(self) -> bool:
        """Check Ollama connection and model availability"""
        try:
            response = await self.client.get(f"{self.ollama_url}/api/tags")
            if response.status_code == 200:
                models = response.json().get("models", [])
                return any(self.model_name in model["name"] for model in models)
            return False
        except:
            return False

    async def process_user_input(self, user_input: str):
        """Process user input through the LangGraph agent"""
        try:
            # Create initial state
            initial_state = AgentState(
                messages=[],
                user_input=user_input
            )
            
            # Run the agent graph
            config = {"configurable": {"thread_id": "cli_session"}}
            final_state = await self.graph.ainvoke(initial_state, config)
            
            return final_state
            
        except Exception as e:
            print(f"❌ Agent processing error: {e}")
            return None

    def show_status(self):
        """Show system status and capabilities"""
        print(f"\n{'='*60}")
        print("🤖 ReAct CLI Agent Status")
        print(f"{'='*60}")
        print(f"🖥️  System: {platform.system()} {platform.release()}")
        print(f"🔐 Admin Rights: {'✅ Yes' if self.is_admin else '❌ No'}")
        print(f"🧠 AI Model: {self.model_name}")
        print(f"🔗 Ollama URL: {self.ollama_url}")
        
        print(f"\n🎯 Capabilities:")
        print("  • Natural language conversation")
        print("  • Intelligent command generation")
        print("  • Risk assessment and safety checks")
        print("  • Administrator privilege handling")
        print("  • ReAct reasoning and decision making")
        
        if not self.is_admin:
            print(f"\n⚠️  Note: Some commands may require administrator privileges.")
            if self.system == "windows":
                print("   Run as Administrator for full functionality.")
            else:
                print("   Run with sudo for full functionality.")

def check_admin_and_warn():
    """Check admin status and provide guidance"""
    system = platform.system().lower()
    is_admin = False
    
    try:
        if system == "windows":
            is_admin = ctypes.windll.shell32.IsUserAnAdmin()
        else:
            is_admin = os.getuid() == 0
    except:
        pass
    
    if not is_admin:
        print("⚠️  WARNING: Not running with administrator privileges!")
        if system == "windows":
            print("   For full functionality, run as Administrator")
        else:
            print("   For full functionality, run with: sudo python script.py")
        print("   Some commands may require privilege escalation\n")
    
    return is_admin

async def main():
    print("🚀 Starting ReAct CLI Agent with LangGraph...")
    
    # Check admin status
    is_admin = check_admin_and_warn()
    
    # Initialize agent
    agent = ReActCLIAgent()
    
    # Check Ollama connection
    print("🔗 Checking Ollama connection...")
    if not await agent.check_ollama_connection():
        print("❌ Cannot connect to Ollama or model not available")
        print("Please ensure:")
        print("   1. Ollama is running: ollama serve")
        print("   2. Model is installed: ollama pull llama3.1")
        sys.exit(1)
    
    print("✅ Connected to Ollama successfully!")
    
    # Show status
    agent.show_status()
    
    print(f"\n{'='*60}")
    print("🤖 ReAct CLI Agent Ready!")
    print("💬 Tell me what you want to accomplish, and I'll help you with CLI commands.")
    print("Type 'help', 'status', or 'quit' for special commands.\n")
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if not user_input:
                continue
                
            # Handle special commands
            if user_input.lower() in ['quit', 'exit', 'bye']:
                print("🤖 Goodbye! Stay safe with your CLI adventures! 👋")
                break
            elif user_input.lower() == 'help':
                print("\n🆘 Help:")
                print("  • Chat naturally about CLI tasks")
                print("  • I'll understand, analyze, and propose commands")
                print("  • I'll ask for permission before executing anything")
                print("  • Type 'status' to see system information")
                print("  • Type 'quit' to exit")
                continue
            elif user_input.lower() == 'status':
                agent.show_status()
                continue
            
            # Process through ReAct agent
            print(f"\n🔄 Processing your request through ReAct agent...")
            final_state = await agent.process_user_input(user_input)
            
            if final_state:
                print("✅ Task processing complete!")
            else:
                print("❌ Failed to process the request")
            
        except KeyboardInterrupt:
            print("\n🤖 Goodbye! 👋")
            break
        except Exception as e:
            print(f"❌ Unexpected error: {e}")
    
    await agent.client.aclose()

if __name__ == "__main__":
    # Install required packages check
    try:
        from langgraph.graph import StateGraph
    except ImportError:
        print("❌ LangGraph not installed. Install with:")
        print("   pip install langgraph langchain langchain-community")
        sys.exit(1)
    
    asyncio.run(main())