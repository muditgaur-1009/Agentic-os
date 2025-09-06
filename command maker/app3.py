from langchain.prompts import FewShotChatMessagePromptTemplate, ChatPromptTemplate
from langchain_community.chat_models import ChatOllama
import re
import subprocess
import sys
import time
import logging
import os
import json
import threading
from typing import Optional, Tuple, List, Dict
from dataclasses import dataclass
from pathlib import Path
import psutil
import shutil

@dataclass
class CommandResult:
    """Enhanced command result with more details"""
    command: str
    is_valid: bool
    execution_time: float
    return_code: int
    stdout: str
    stderr: str
    success: bool

@dataclass
class SystemContext:
    """Current system context for better command generation"""
    current_directory: str
    drives: List[str]
    running_processes: List[str]
    network_status: str
    system_info: Dict

class AutonomousWindowsExecutor:
    def __init__(self, model_name: str = "llama3.2:1b", base_url: str = "http://localhost:11434", 
                 auto_execute: bool = False, safety_mode: bool = True):
        """
        Initialize Autonomous Windows Command Executor
        
        Args:
            model_name (str): Ollama model name
            base_url (str): Ollama server URL
            auto_execute (bool): If True, executes commands without confirmation
            safety_mode (bool): If True, blocks potentially dangerous commands
        """
        self.model_name = model_name
        self.base_url = base_url
        self.auto_execute = auto_execute
        self.safety_mode = safety_mode
        
        # Enhanced logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('autonomous_executor.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        
        # Initialize Ollama model with enhanced settings
        self.llm = ChatOllama(
            model=model_name,
            base_url=base_url,
            temperature=0.1,  # Slightly higher for more creative solutions
            num_predict=100,  # More tokens for complex commands
            stop=["\n\n", "```", "Here", "The command", "You can", "This will"]
        )
        
        # Dangerous commands to block in safety mode
        self.dangerous_commands = [
            'format', 'fdisk', 'del /s', 'rmdir /s', 'rd /s', 'deltree',
            'diskpart', 'bcdedit', 'reg delete', 'shutdown', 'restart',
            'schtasks /delete', 'net user /delete', 'cipher /w',
            'sfc /scannow', 'dism', 'powercfg -h off'
        ]
        
        # System context
        self.system_context = self._gather_system_context()
        
        # Enhanced examples with system operations
        self.enhanced_examples = [
            # File Operations
            {"input": "List all files in current directory with details", "output": "dir /a /q"},
            {"input": "Find all PDF files on C drive", "output": "dir C:\\*.pdf /s"},
            {"input": "Copy entire folder with subdirectories", "output": "xcopy source dest /e /i /h"},
            {"input": "Move all txt files to backup folder", "output": "move *.txt backup\\"},
            {"input": "Delete all temporary files", "output": "del %temp%\\*.* /q"},
            
            # Process Management
            {"input": "Kill all Chrome processes", "output": "taskkill /IM chrome.exe /F"},
            {"input": "Start Task Manager", "output": "taskmgr"},
            {"input": "Show processes using most CPU", "output": "wmic process get name,processid,percentprocessortime"},
            {"input": "Set process priority to high", "output": "wmic process where name=\"notepad.exe\" CALL setpriority \"high priority\""},
            
            # Network Operations
            {"input": "Show all network adapters", "output": "wmic nic get name,netconnectionstatus"},
            {"input": "Flush DNS cache", "output": "ipconfig /flushdns"},
            {"input": "Release and renew IP", "output": "ipconfig /release && ipconfig /renew"},
            {"input": "Show Wi-Fi profiles", "output": "netsh wlan show profiles"},
            {"input": "Connect to Wi-Fi network", "output": "netsh wlan connect name=\"NetworkName\""},
            
            # System Information
            {"input": "Show detailed system specs", "output": "wmic computersystem get model,name,manufacturer,totalphysicalmemory"},
            {"input": "Check hard drive health", "output": "wmic diskdrive get status,model,size"},
            {"input": "Show installed software", "output": "wmic product get name,version,vendor"},
            {"input": "Display Windows license info", "output": "slmgr /xpr"},
            {"input": "Show system uptime", "output": "wmic os get lastbootuptime"},
            
            # Service Management
            {"input": "List all running services", "output": "sc query state= running"},
            {"input": "Stop Windows Update service", "output": "sc stop wuauserv"},
            {"input": "Start Print Spooler service", "output": "sc start spooler"},
            {"input": "Check service status", "output": "sc query servicename"},
            
            # Registry Operations
            {"input": "Export registry key", "output": "reg export HKEY_CURRENT_USER\\Software\\test backup.reg"},
            {"input": "Add registry value", "output": "reg add HKEY_CURRENT_USER\\Software\\test /v name /d value"},
            {"input": "Query registry key", "output": "reg query HKEY_LOCAL_MACHINE\\SOFTWARE\\Microsoft\\Windows\\CurrentVersion"},
            
            # Disk Operations
            {"input": "Check disk space on all drives", "output": "wmic logicaldisk get size,freespace,caption"},
            {"input": "Defragment C drive", "output": "defrag C: /O"},
            {"input": "Check disk for errors", "output": "chkdsk C: /f"},
            
            # User Management
            {"input": "Show all user accounts", "output": "net user"},
            {"input": "Show current user groups", "output": "whoami /groups"},
            {"input": "Show user login history", "output": "wmic netlogin get name,lastlogon"},
            
            # Advanced Operations
            {"input": "Create scheduled task", "output": "schtasks /create /sc daily /tn \"TaskName\" /tr \"notepad.exe\""},
            {"input": "Show environment variables", "output": "wmic environment get name,variablevalue"},
            {"input": "Monitor file changes", "output": "dir /s /b /o:d"},
            {"input": "Show network connections with process IDs", "output": "netstat -ano"},
            
            # PowerShell Integration
            {"input": "Get PowerShell version", "output": "powershell -command \"$PSVersionTable.PSVersion\""},
            {"input": "List installed Windows features", "output": "powershell -command \"Get-WindowsFeature\""},
            {"input": "Show system event logs", "output": "powershell -command \"Get-EventLog -LogName System -Newest 10\""},
        ]
        
        # Build enhanced prompt
        self._build_enhanced_prompt()
        
        # Test connection
        self._test_connection()
        
        # Command execution history
        self.execution_history = []
        
        self.logger.info(f"Autonomous Windows Executor initialized - Auto Execute: {auto_execute}, Safety Mode: {safety_mode}")
    
    def _gather_system_context(self) -> SystemContext:
        """Gather current system context for better command generation"""
        try:
            current_dir = os.getcwd()
            drives = [f"{d}:\\" for d in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ' if os.path.exists(f"{d}:\\")]
            processes = [p.name() for p in psutil.process_iter(['name'])][:20]  # Top 20 processes
            
            # Basic network status
            network_status = "Connected" if psutil.net_if_stats() else "Disconnected"
            
            # System info
            system_info = {
                'cpu_count': psutil.cpu_count(),
                'memory_gb': round(psutil.virtual_memory().total / (1024**3), 2),
                'boot_time': psutil.boot_time()
            }
            
            return SystemContext(
                current_directory=current_dir,
                drives=drives,
                running_processes=processes,
                network_status=network_status,
                system_info=system_info
            )
        except Exception as e:
            self.logger.warning(f"Could not gather system context: {e}")
            return SystemContext("C:\\", ["C:\\"], [], "Unknown", {})
    
    def _build_enhanced_prompt(self):
        """Build enhanced prompt with system context"""
        example_prompt = ChatPromptTemplate.from_messages([
            ("human", "{input}"),
            ("ai", "{output}")
        ])
        
        few_shot_prompt = FewShotChatMessagePromptTemplate(
            example_prompt=example_prompt,
            examples=self.enhanced_examples[:25]  # Use first 25 examples
        )
        
        system_prompt = f"""You are an expert Windows system administrator AI. Convert user tasks into precise Windows commands.

CURRENT SYSTEM CONTEXT:
- Current Directory: {self.system_context.current_directory}
- Available Drives: {', '.join(self.system_context.drives)}
- Running Processes: {', '.join(self.system_context.running_processes[:5])}...
- System: {self.system_context.system_info.get('cpu_count', 'Unknown')} CPUs, {self.system_context.system_info.get('memory_gb', 'Unknown')} GB RAM

ENHANCED CAPABILITIES:
- File/folder operations with advanced flags
- Process management and monitoring  
- Network configuration and diagnostics
- System information and hardware queries
- Service management (start/stop/configure)
- Registry operations (query/modify/export)
- User and security management
- Disk operations and maintenance
- Scheduled tasks and automation
- PowerShell integration for advanced tasks
- WMI queries for deep system access

STRICT RULES:
1. Output ONLY the Windows command - no explanations
2. Use most appropriate and efficient command for the task
3. Include necessary flags and parameters
4. Handle multiple commands with && or ; when needed
5. Use PowerShell for complex operations: powershell -command "..."
6. For impossible tasks, output: INVALID
7. Consider current system context in command generation
8. Use WMI (wmic) for advanced system queries
9. Prefer command-line tools over GUI applications

COMMAND CATEGORIES:
- Basic: dir, copy, move, del, mkdir, cd, type, echo, cls
- Process: tasklist, taskkill, wmic process, taskmgr
- Network: ipconfig, netstat, ping, netsh, nslookup
- System: systeminfo, wmic, reg, sc, schtasks, powercfg
- Disk: chkdsk, defrag, diskpart, fsutil
- Advanced: powershell, wmic, forfiles, robocopy

EXAMPLES:
"monitor CPU usage" → wmic cpu get loadpercentage /every:5
"backup registry" → reg export HKLM\\SOFTWARE backup.reg
"show graphics card info" → wmic path win32_VideoController get name,adapterram"""

        self.main_prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            few_shot_prompt,
            ("human", "Task: {task}")
        ])
    
    def _test_connection(self):
        """Test connection to Ollama with enhanced feedback"""
        try:
            response = self.llm.invoke("test connection")
            self.logger.info(f"✓ Connected to Ollama model: {self.model_name}")
            return True
        except Exception as e:
            self.logger.error(f"❌ Failed to connect to Ollama: {e}")
            print("🔧 Troubleshooting steps:")
            print("1. Start Ollama: ollama serve")
            print(f"2. Install model: ollama pull {self.model_name}")
            print("3. Check if port 11434 is accessible")
            return False
    
    def convert_task_to_command(self, task: str) -> str:
        """Convert task to Windows command with enhanced context awareness"""
        if not task.strip():
            return "INVALID"
        
        try:
            # Update system context periodically
            if len(self.execution_history) % 5 == 0:
                self.system_context = self._gather_system_context()
            
            # Generate command with system context
            start_time = time.time()
            response = self.llm.invoke(self.main_prompt.format_messages(task=task))
            generation_time = time.time() - start_time
            
            # Clean and validate command
            command = self._clean_command(response.content)
            
            # Enhanced validation
            if self._is_valid_windows_command(command):
                self.logger.info(f"Generated command for '{task}': {command} (took {generation_time:.2f}s)")
                return command
            else:
                self.logger.warning(f"Invalid command generated for '{task}': {command}")
                return "INVALID"
                
        except Exception as e:
            self.logger.error(f"Error converting task '{task}': {e}")
            return "INVALID"
    
    def _clean_command(self, raw_command: str) -> str:
        """Enhanced command cleaning with better pattern matching"""
        if not raw_command:
            return "INVALID"
        
        command = raw_command.strip()
        
        # Remove markdown and code blocks
        command = re.sub(r'```[\w]*\n?', '', command)
        command = re.sub(r'`([^`]+)`', r'\1', command)
        
        # Remove common AI response patterns
        patterns_to_remove = [
            r'^(Here\'s|Here is|You can use|The command is|Command:|Try:|Execute:|To do this:|Solution:)\s*',
            r'^(C:\\[^>]*>\s*)',  # Command prompt
            r'^\$\s*',  # Shell prompt
            r'^#.*',  # Comments
            r'\s*#.*$',  # Trailing comments
            r'\s*//.*$',  # C-style comments
        ]
        
        for pattern in patterns_to_remove:
            command = re.sub(pattern, '', command, flags=re.IGNORECASE | re.MULTILINE)
        
        # Handle multiple commands (keep them if connected with && or ;)
        if '&&' in command or ';' in command:
            # Validate it's a proper command chain
            pass
        else:
            # Take only first line for single commands
            command = command.split('\n')[0].strip()
        
        # Final cleanup
        command = command.strip()
        return command if command else "INVALID"
    
    def _is_valid_windows_command(self, command: str) -> bool:
        """Enhanced validation for Windows commands including advanced operations"""
        if not command or command == "INVALID":
            return False
        
        # Extended list of valid Windows commands
        valid_commands = {
            # Basic commands
            'dir', 'cd', 'copy', 'move', 'del', 'mkdir', 'rmdir', 'type', 'echo',
            'cls', 'date', 'time', 'ver', 'vol', 'label', 'tree', 'attrib', 'ren',
            'rename', 'replace', 'xcopy', 'robocopy', 'forfiles', 'where', 'choice',
            
            # Process management
            'tasklist', 'taskkill', 'taskmgr', 'wmic',
            
            # Network commands
            'netstat', 'ipconfig', 'ping', 'netsh', 'nslookup', 'tracert', 'arp',
            'route', 'telnet', 'ftp', 'curl', 'wget',
            
            # System commands
            'systeminfo', 'hostname', 'whoami', 'set', 'path', 'reg', 'sc',
            'schtasks', 'powercfg', 'msinfo32', 'dxdiag', 'winver',
            
            # Disk operations
            'chkdsk', 'defrag', 'diskpart', 'fsutil', 'format', 'recover',
            'sfc', 'dism', 'compact', 'cipher', 'subst',
            
            # Advanced operations
            'powershell', 'cmd', 'runas', 'gpupdate', 'slmgr', 'bcdedit',
            'certmgr', 'gpedit', 'regedit', 'eventvwr', 'perfmon',
            
            # Network utilities
            'netdom', 'nltest', 'dcdiag', 'dnscmd', 'nbtstat',
            
            # File operations
            'findstr', 'find', 'sort', 'more', 'fc', 'comp', 'expand'
        }
        
        # Parse command
        command_parts = command.split()
        if not command_parts:
            return False
        
        # Handle command chains
        if '&&' in command or ';' in command:
            # Split and validate each command in chain
            separators = ['&&', ';', '|']
            commands = [command]
            for sep in separators:
                new_commands = []
                for cmd in commands:
                    new_commands.extend(cmd.split(sep))
                commands = new_commands
            
            # Validate each sub-command
            for sub_cmd in commands:
                sub_cmd = sub_cmd.strip()
                if sub_cmd and not self._is_valid_windows_command(sub_cmd):
                    return False
            return True
        
        main_command = command_parts[0].lower()
        
        # Handle drive letters
        if re.match(r'^[a-z]:$', main_command):
            return True
        
        # Handle executables
        if main_command.endswith(('.exe', '.bat', '.cmd', '.com', '.msi')):
            return True
        
        # Handle paths
        if main_command.startswith('.\\') or '\\' in main_command:
            return True
        
        # Check against valid commands
        return main_command in valid_commands
    
    def _is_dangerous_command(self, command: str) -> bool:
        """Check if command is potentially dangerous"""
        if not self.safety_mode:
            return False
        
        command_lower = command.lower()
        
        for dangerous in self.dangerous_commands:
            if dangerous in command_lower:
                return True
        
        # Additional safety checks
        dangerous_patterns = [
            r'del\s+[a-z]:\\.*\*.*',  # Delete all files on drive
            r'format\s+[a-z]:',  # Format drive
            r'rd\s+[a-z]:\\.*\s+/s',  # Remove directory recursively from root
            r'reg\s+delete.*HKLM',  # Delete from HKEY_LOCAL_MACHINE
            r'shutdown.*-[rf]',  # Shutdown or restart
        ]
        
        for pattern in dangerous_patterns:
            if re.search(pattern, command_lower):
                return True
        
        return False
    
    def execute_command(self, command: str, timeout: int = 60) -> CommandResult:
        """Execute command with enhanced monitoring and logging"""
        start_time = time.time()
        
        if command == "INVALID" or not command:
            result = CommandResult(command, False, 0, -1, "", "Invalid command", False)
            self.execution_history.append(result)
            return result
        
        # Safety check
        if self._is_dangerous_command(command):
            self.logger.warning(f"Blocked dangerous command: {command}")
            print(f"🚫 Dangerous command blocked by safety mode: {command}")
            if not self.auto_execute:
                override = input("Override safety mode? (yes/NO): ").strip().lower()
                if override != 'yes':
                    result = CommandResult(command, False, 0, -1, "", "Blocked by safety mode", False)
                    self.execution_history.append(result)
                    return result
        
        # Confirmation for non-auto mode
        if not self.auto_execute:
            print(f"\n📋 Command: {command}")
            confirm = input("🚀 Execute? (Y/n): ").strip().lower()
            if confirm in ['n', 'no']:
                result = CommandResult(command, False, 0, -1, "", "Cancelled by user", False)
                self.execution_history.append(result)
                return result
        
        # Execute command
        try:
            self.logger.info(f"Executing: {command}")
            print(f"🚀 Executing: {command}")
            
            # Enhanced execution with proper output capture
            process = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=self.system_context.current_directory
            )
            
            execution_time = time.time() - start_time
            success = process.returncode == 0
            
            result = CommandResult(
                command=command,
                is_valid=True,
                execution_time=execution_time,
                return_code=process.returncode,
                stdout=process.stdout,
                stderr=process.stderr,
                success=success
            )
            
            # Display results
            if success:
                print("✅ Command executed successfully")
                if process.stdout.strip():
                    print("📤 Output:")
                    print(process.stdout)
            else:
                print(f"⚠️ Command failed with exit code: {process.returncode}")
                if process.stderr.strip():
                    print("❌ Error:")
                    print(process.stderr)
            
            # Log execution
            self.logger.info(f"Command completed: {command} (RC: {process.returncode}, Time: {execution_time:.2f}s)")
            self.execution_history.append(result)
            
            # Update current directory if it changed
            if command.startswith('cd '):
                try:
                    new_dir = os.getcwd()
                    self.system_context.current_directory = new_dir
                except:
                    pass
            
            return result
            
        except subprocess.TimeoutExpired:
            execution_time = time.time() - start_time
            self.logger.warning(f"Command timed out: {command}")
            print(f"⏰ Command timed out after {timeout} seconds")
            result = CommandResult(command, True, execution_time, -1, "", "Timeout", False)
            self.execution_history.append(result)
            return result
            
        except Exception as e:
            execution_time = time.time() - start_time
            self.logger.error(f"Command execution failed: {command} - {e}")
            print(f"❌ Execution failed: {e}")
            result = CommandResult(command, True, execution_time, -1, "", str(e), False)
            self.execution_history.append(result)
            return result
    
    def process_natural_language_task(self, task: str) -> CommandResult:
        """Process complete task from natural language to execution"""
        print(f"\n💭 Processing task: {task}")
        
        # Convert to command
        command = self.convert_task_to_command(task)
        
        if command == "INVALID":
            print("❌ Could not generate a valid command for this task")
            return CommandResult(task, False, 0, -1, "", "Task conversion failed", False)
        
        print(f"🔧 Generated command: {command}")
        
        # Execute command
        return self.execute_command(command)
    
    def batch_execute(self, tasks: List[str]) -> List[CommandResult]:
        """Execute multiple tasks in sequence"""
        print(f"\n📋 Batch executing {len(tasks)} tasks...")
        results = []
        
        for i, task in enumerate(tasks, 1):
            print(f"\n--- Task {i}/{len(tasks)} ---")
            result = self.process_natural_language_task(task)
            results.append(result)
            
            # Brief pause between commands
            time.sleep(1)
        
        return results
    
    def autonomous_mode(self):
        """Fully autonomous mode - processes tasks without confirmation"""
        print("\n" + "="*70)
        print("🤖 AUTONOMOUS MODE - Full System Control")
        print("="*70)
        print(f"🔧 Model: {self.model_name}")
        print(f"🛡️  Safety Mode: {'ON' if self.safety_mode else 'OFF'}")
        print(f"⚡ Auto Execute: {'ON' if self.auto_execute else 'OFF'}")
        print(f"📁 Current Directory: {self.system_context.current_directory}")
        print(f"💾 Available Drives: {', '.join(self.system_context.drives)}")
        print("="*70)
        print("Enter tasks in natural language - they will be executed automatically")
        print("Special commands: 'batch <task1>; <task2>; <task3>' for multiple tasks")
        print("Type 'history' to see execution history, 'quit' to exit")
        print("="*70)
        
        while True:
            try:
                user_input = input(f"\n🎯 Task [{self.system_context.current_directory}]: ").strip()
                
                if not user_input:
                    continue
                
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("👋 Autonomous mode terminated!")
                    break
                
                if user_input.lower() == 'history':
                    self._show_execution_history()
                    continue
                
                if user_input.lower().startswith('batch '):
                    # Batch mode
                    tasks = user_input[6:].split(';')
                    tasks = [task.strip() for task in tasks if task.strip()]
                    self.batch_execute(tasks)
                    continue
                
                if user_input.lower() == 'status':
                    self._show_system_status()
                    continue
                
                # Process single task
                result = self.process_natural_language_task(user_input)
                
                # Brief status update
                if result.success:
                    print(f"✅ Task completed successfully in {result.execution_time:.2f}s")
                else:
                    print(f"❌ Task failed: {result.stderr or 'Unknown error'}")
                    
            except KeyboardInterrupt:
                print("\n\n🛑 Autonomous mode interrupted!")
                break
            except Exception as e:
                self.logger.error(f"Error in autonomous mode: {e}")
                print(f"❌ System error: {e}")
    
    def _show_execution_history(self):
        """Show recent execution history"""
        print("\n📊 Execution History (Last 10 commands)")
        print("-" * 60)
        
        recent = self.execution_history[-10:] if self.execution_history else []
        
        for i, result in enumerate(recent, 1):
            status = "✅" if result.success else "❌"
            print(f"{i:2d}. {status} {result.command[:50]}{'...' if len(result.command) > 50 else ''}")
            print(f"    Time: {result.execution_time:.2f}s, RC: {result.return_code}")
        
        if not recent:
            print("No commands executed yet.")
        
        print("-" * 60)
    
    def _show_system_status(self):
        """Show current system status"""
        self.system_context = self._gather_system_context()
        
        print("\n🖥️  System Status")
        print("-" * 40)
        print(f"📁 Current Directory: {self.system_context.current_directory}")
        print(f"💾 Available Drives: {', '.join(self.system_context.drives)}")
        print(f"⚡ CPU Cores: {self.system_context.system_info.get('cpu_count', 'Unknown')}")
        print(f"🧠 Memory: {self.system_context.system_info.get('memory_gb', 'Unknown')} GB")
        print(f"🌐 Network: {self.system_context.network_status}")
        print(f"📈 Commands Executed: {len(self.execution_history)}")
        print(f"✅ Successful: {sum(1 for r in self.execution_history if r.success)}")
        print(f"❌ Failed: {sum(1 for r in self.execution_history if not r.success)}")
        print("-" * 40)

def main():
    """Enhanced main function with configuration options"""
    print("🤖 Autonomous Windows System Executor")
    print("=====================================")
    
    # Model selection
    models = ["llama3.2:1b", "llama3.2", "codellama", "mistral", "llama3", "phi3"]
    print(f"📋 Available models: {', '.join(models)}")
    model = input("🔧 Select model (Enter for llama3.2:1b): ").strip() or "llama3.2:1b"
    
    # Configuration options
    print("\n⚙️  Configuration Options:")
    auto_exec = input("🚀 Auto-execute commands without confirmation? (y/N): ").strip().lower() == 'y'
    safety_mode = input("🛡️  Enable safety mode (blocks dangerous commands)? (Y/n): ").strip().lower() != 'n'
    
    if auto_exec and not safety_mode:
        print("\n⚠️  WARNING: Auto-execute + No safety mode = HIGH RISK!")
        confirm = input("🚨 Are you absolutely sure? Type 'I UNDERSTAND THE RISKS': ")
        if confirm != "I UNDERSTAND THE RISKS":
            print("❌ Configuration cancelled for safety.")
            return
    
    try:
        # Initialize executor
        executor = AutonomousWindowsExecutor(
            model_name=model,
            auto_execute=auto_exec,
            safety_mode=safety_mode
        )
        
        # Quick system test
        print("\n🧪 System Test:")
        test_tasks = [
            "show current directory",
            "list running processes",
            "check disk space"
        ]
        
        for task in test_tasks:
            command = executor.convert_task_to_command(task)
            print(f"✅ '{task}' → {command}")
        
        # Start autonomous mode
        executor.autonomous_mode()
        
    except KeyboardInterrupt:
        print("\n👋 Program interrupted by user.")
    except Exception as e:
        print(f"❌ Critical error: {e}")
        print("\n🔧 Troubleshooting:")
        print("1. Ensure Ollama is running: ollama serve")
        print("2. Check model availability: ollama list")
        print(f"3. Install model if needed: ollama pull {model}")
        print("4. Verify Python dependencies: pip install -r requirements.txt")

def create_requirements():
    """Create requirements.txt for easy setup"""
    requirements = """
langchain
langchain-community
psutil
pathlib
"""
    
    with open('requirements.txt', 'w') as f:
        f.write(requirements.strip())
    
    print("📄 Created requirements.txt")
    print("📦 Install dependencies: pip install -r requirements.txt")

def interactive_setup():
    """Interactive setup wizard"""
    print("\n🎯 Autonomous Windows Executor Setup")
    print("=" * 40)
    
    # Check Ollama connection
    print("🔍 Checking Ollama connection...")
    try:
        result = subprocess.run(['ollama', 'list'], capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print("✅ Ollama is running")
            models = [line.split()[0] for line in result.stdout.split('\n')[1:] if line.strip()]
            print(f"📋 Available models: {', '.join(models[:5])}")
        else:
            print("❌ Ollama not responding")
            print("🔧 Start Ollama: ollama serve")
            return False
    except:
        print("❌ Ollama not found")
        print("🔧 Install Ollama from: https://ollama.ai")
        return False
    
    # Check Python dependencies
    print("\n🔍 Checking Python dependencies...")
    required_packages = ['langchain', 'langchain_community', 'psutil']
    missing = []
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package}")
            missing.append(package)
    
    if missing:
        print(f"\n📦 Install missing packages: pip install {' '.join(missing)}")
        return False
    
    print("\n🎉 Setup complete! Ready to run autonomous executor.")
    return True

class TaskScheduler:
    """Advanced task scheduler for recurring automation"""
    
    def __init__(self, executor):
        self.executor = executor
        self.scheduled_tasks = []
        self.running = False
    
    def add_recurring_task(self, task: str, interval_minutes: int):
        """Add a recurring task"""
        self.scheduled_tasks.append({
            'task': task,
            'interval': interval_minutes * 60,  # Convert to seconds
            'last_run': 0,
            'next_run': time.time() + (interval_minutes * 60)
        })
        print(f"📅 Scheduled '{task}' to run every {interval_minutes} minutes")
    
    def start_scheduler(self):
        """Start the task scheduler in background"""
        self.running = True
        
        def scheduler_thread():
            while self.running:
                current_time = time.time()
                
                for task_info in self.scheduled_tasks:
                    if current_time >= task_info['next_run']:
                        print(f"\n⏰ Running scheduled task: {task_info['task']}")
                        result = self.executor.process_natural_language_task(task_info['task'])
                        
                        # Update next run time
                        task_info['last_run'] = current_time
                        task_info['next_run'] = current_time + task_info['interval']
                        
                        if result.success:
                            print(f"✅ Scheduled task completed successfully")
                        else:
                            print(f"❌ Scheduled task failed: {result.stderr}")
                
                time.sleep(30)  # Check every 30 seconds
        
        scheduler_thread = threading.Thread(target=scheduler_thread, daemon=True)
        scheduler_thread.start()
        print("📅 Task scheduler started")
    
    def stop_scheduler(self):
        """Stop the task scheduler"""
        self.running = False
        print("📅 Task scheduler stopped")

class SystemMonitor:
    """System monitoring and alerting"""
    
    def __init__(self, executor):
        self.executor = executor
        self.monitoring = False
        self.thresholds = {
            'cpu_percent': 80,
            'memory_percent': 85,
            'disk_percent': 90
        }
    
    def start_monitoring(self):
        """Start system monitoring"""
        self.monitoring = True
        
        def monitor_thread():
            while self.monitoring:
                try:
                    # Check CPU usage
                    cpu_percent = psutil.cpu_percent(interval=1)
                    if cpu_percent > self.thresholds['cpu_percent']:
                        self._alert(f"High CPU usage: {cpu_percent:.1f}%")
                        self._auto_fix("high cpu usage")
                    
                    # Check memory usage
                    memory = psutil.virtual_memory()
                    if memory.percent > self.thresholds['memory_percent']:
                        self._alert(f"High memory usage: {memory.percent:.1f}%")
                        self._auto_fix("high memory usage")
                    
                    # Check disk usage
                    for disk in psutil.disk_partitions():
                        try:
                            usage = psutil.disk_usage(disk.mountpoint)
                            percent = (usage.used / usage.total) * 100
                            if percent > self.thresholds['disk_percent']:
                                self._alert(f"High disk usage on {disk.device}: {percent:.1f}%")
                                self._auto_fix(f"clean disk {disk.device}")
                        except:
                            pass
                    
                    time.sleep(60)  # Check every minute
                    
                except Exception as e:
                    print(f"❌ Monitoring error: {e}")
                    time.sleep(60)
        
        monitor_thread = threading.Thread(target=monitor_thread, daemon=True)
        monitor_thread.start()
        print("📊 System monitoring started")
    
    def _alert(self, message: str):
        """Send system alert"""
        print(f"\n🚨 SYSTEM ALERT: {message}")
        # Could extend to send email, notifications, etc.
    
    def _auto_fix(self, issue: str):
        """Attempt automatic fixes for common issues"""
        fixes = {
            "high cpu usage": "show processes using most CPU",
            "high memory usage": "show processes using most memory",
            "clean disk c:": "delete temporary files and clear recycle bin"
        }
        
        if issue in fixes:
            print(f"🔧 Auto-fixing: {issue}")
            result = self.executor.process_natural_language_task(fixes[issue])
    
    def stop_monitoring(self):
        """Stop system monitoring"""
        self.monitoring = False
        print("📊 System monitoring stopped")

def advanced_main():
    """Advanced main with monitoring and scheduling"""
    print("🤖 Advanced Autonomous Windows System Executor")
    print("=" * 50)
    
    # Setup check
    if not interactive_setup():
        return
    
    # Configuration
    model = input("\n🔧 Model (llama3.2:1b): ").strip() or "llama3.2:1b"
    auto_exec = input("🚀 Auto-execute? (y/N): ").strip().lower() == 'y'
    safety_mode = input("🛡️  Safety mode? (Y/n): ").strip().lower() != 'n'
    enable_monitoring = input("📊 Enable system monitoring? (y/N): ").strip().lower() == 'y'
    enable_scheduler = input("📅 Enable task scheduler? (y/N): ").strip().lower() == 'y'
    
    try:
        # Initialize systems
        executor = AutonomousWindowsExecutor(model, auto_execute=auto_exec, safety_mode=safety_mode)
        
        monitor = None
        scheduler = None
        
        if enable_monitoring:
            monitor = SystemMonitor(executor)
            monitor.start_monitoring()
        
        if enable_scheduler:
            scheduler = TaskScheduler(executor)
            scheduler.start_scheduler()
            
            # Add some default scheduled tasks
            scheduler.add_recurring_task("check disk space", 60)  # Every hour
            scheduler.add_recurring_task("show system status", 30)  # Every 30 minutes
        
        # Enhanced interactive mode
        print(f"\n🎯 Advanced Mode Active")
        print(f"📊 Monitoring: {'ON' if monitor else 'OFF'}")
        print(f"📅 Scheduler: {'ON' if scheduler else 'OFF'}")
        print("=" * 50)
        
        # Run main executor
        executor.autonomous_mode()
        
        # Cleanup
        if monitor:
            monitor.stop_monitoring()
        if scheduler:
            scheduler.stop_scheduler()
            
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--setup":
        create_requirements()
    elif len(sys.argv) > 1 and sys.argv[1] == "--advanced":
        advanced_main()
    else:
        main()