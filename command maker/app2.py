from langchain.prompts import FewShotChatMessagePromptTemplate, ChatPromptTemplate
from langchain_community.chat_models import ChatOllama
import re
import subprocess
import sys
import time
import logging
from typing import Optional, Tuple
from dataclasses import dataclass

@dataclass
class CommandResult:
    """Simple command result for Windows"""
    command: str
    is_valid: bool
    execution_time: float

class WindowsTaskToCommandConverter:
    def __init__(self, model_name: str = "llama3.2:1b", base_url: str = "http://localhost:11434"):
        """
        Initialize Windows-specific Task to Command converter
        
        Args:
            model_name (str): Ollama model name
            base_url (str): Ollama server URL
        """
        self.model_name = model_name
        self.base_url = base_url
        
        # Setup basic logging
        logging.basicConfig(level=logging.WARNING)
        self.logger = logging.getLogger(__name__)
        
        # Initialize Ollama model
        self.llm = ChatOllama(
            model=model_name,
            base_url=base_url,
            temperature=0,
            num_predict=50,
            stop=["\n", "```", "Here", "The", "You", "This", "Command:", "C:\\>"]
        )
        
        # Windows-specific examples
        self.windows_examples = [
            {"input": "List all files in current directory", "output": "dir"},
            {"input": "List files with details", "output": "dir /a"},
            {"input": "Show hidden files", "output": "dir /ah"},
            {"input": "Create a new directory called projects", "output": "mkdir projects"},
            {"input": "Copy file.txt to backup.txt", "output": "copy file.txt backup.txt"},
            {"input": "Move document.pdf to Documents folder", "output": "move document.pdf Documents\\"},
            {"input": "Delete a file named oldfile.txt", "output": "del oldfile.txt"},
            {"input": "Show current directory", "output": "cd"},
            {"input": "Change to C drive", "output": "c:"},
            {"input": "Go to Documents folder", "output": "cd Documents"},
            {"input": "Go back to parent directory", "output": "cd .."},
            {"input": "Show running processes", "output": "tasklist"},
            {"input": "Kill process by PID 1234", "output": "taskkill /PID 1234"},
            {"input": "Kill process by name notepad", "output": "taskkill /IM notepad.exe"},
            {"input": "Show network connections", "output": "netstat -an"},
            {"input": "Check disk space", "output": "dir /-c"},
            {"input": "Show system information", "output": "systeminfo"},
            {"input": "Show IP configuration", "output": "ipconfig"},
            {"input": "Show detailed IP info", "output": "ipconfig /all"},
            {"input": "Ping google", "output": "ping google.com"},
            {"input": "Show environment variables", "output": "set"},
            {"input": "Clear screen", "output": "cls"},
            {"input": "Show date", "output": "date /t"},
            {"input": "Show time", "output": "time /t"},
            {"input": "Create empty file test.txt", "output": "echo. > test.txt"},
            {"input": "Display file contents", "output": "type filename.txt"},
            {"input": "Find files by name", "output": "dir filename /s"},
            {"input": "Search for text in file", "output": "findstr \"text\" filename.txt"},
            {"input": "Copy entire directory", "output": "xcopy source dest /e /i"},
            {"input": "Show directory tree", "output": "tree"},
            {"input": "Check file attributes", "output": "attrib filename"},
            {"input": "Rename file", "output": "ren oldname.txt newname.txt"},
            {"input": "Show Windows version", "output": "ver"},
            {"input": "Show logged in users", "output": "query user"},
            {"input": "Show services", "output": "sc query"},
            {"input": "Start a service", "output": "net start servicename"},
            {"input": "Stop a service", "output": "net stop servicename"},
            {"input": "Show installed programs", "output": "wmic product get name"},
            {"input": "Show computer name", "output": "hostname"},
            {"input": "Show current user", "output": "whoami"},
            {"input": "Download file from URL", "output": "curl -O https://example.com/file.zip"}
        ]
        
        # Build prompt template
        self._build_prompt_template()
        
        # Test connection
        self._test_connection()
    
    def _build_prompt_template(self):
        """Build Windows-specific prompt template"""
        example_prompt = ChatPromptTemplate.from_messages([
            ("human", "{input}"),
            ("ai", "{output}")
        ])
        
        few_shot_prompt = FewShotChatMessagePromptTemplate(
            example_prompt=example_prompt,
            examples=self.windows_examples[:20]  # Use first 20 examples
        )
        
        system_prompt = """You are a Windows Command Prompt expert. Convert user tasks into Windows CMD commands.

STRICT RULES:
1. Output ONLY the Windows command - nothing else
2. Use Windows CMD commands (dir, copy, move, del, etc.)
3. Use Windows path separators (backslash \\)
4. No explanations, no extra text, no formatting
5. If task is impossible/unclear, output: INVALID
6. Commands must work in Windows Command Prompt (cmd.exe)
7. Use proper Windows syntax and flags

VALID WINDOWS COMMANDS ONLY:
dir, cd, copy, move, del, mkdir, rmdir, type, echo, cls, date, time, 
tasklist, taskkill, netstat, ipconfig, ping, systeminfo, tree, attrib,
ren, xcopy, robocopy, findstr, wmic, sc, net, whoami, hostname, curl

EXAMPLES:
User: "list files" → dir
User: "copy file" → copy source.txt dest.txt  
User: "impossible task" → INVALID"""

        self.main_prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            few_shot_prompt,
            ("human", "{task}")
        ])
    
    def _test_connection(self):
        """Test connection to Ollama"""
        try:
            self.llm.invoke("test")
            print(f"✓ Connected to Ollama with model: {self.model_name}")
        except Exception as e:
            print(f"❌ Failed to connect to Ollama: {e}")
            print("Make sure Ollama is running with: ollama serve")
            print(f"And model is installed: ollama pull {self.model_name}")
            sys.exit(1)
    
    def convert_task_to_command(self, task: str) -> str:
        """
        Convert task to Windows command - returns ONLY the command string
        
        Args:
            task (str): User task description
            
        Returns:
            str: Windows command or "INVALID" if task cannot be converted
        """
        if not task.strip():
            return "INVALID"
        
        try:
            start_time = time.time()
            
            # Generate command using LLM
            response = self.llm.invoke(self.main_prompt.format_messages(task=task))
            
            # Clean and extract command
            command = self._clean_command(response.content)
            
            # Validate Windows command
            if self._is_valid_windows_command(command):
                return command
            else:
                return "INVALID"
                
        except Exception as e:
            self.logger.error(f"Error converting task '{task}': {e}")
            return "INVALID"
    
    def _clean_command(self, raw_command: str) -> str:
        """Clean the raw command output"""
        if not raw_command:
            return "INVALID"
        
        # Remove common prefixes and suffixes
        command = raw_command.strip()
        
        # Remove markdown and formatting
        command = re.sub(r'```.*?```', '', command, flags=re.DOTALL)
        command = re.sub(r'`([^`]+)`', r'\1', command)
        
        # Remove explanatory prefixes
        prefixes = [
            r'^(Here\'s|Here is|You can use|The command is|Command:|Try:|Execute:)\s*',
            r'^(C:\\[^>]*>\s*)',  # Remove command prompt
            r'^\$\s*',  # Remove shell prompt
        ]
        
        for prefix in prefixes:
            command = re.sub(prefix, '', command, flags=re.IGNORECASE)
        
        # Take only first line
        command = command.split('\n')[0].strip()
        
        # Remove trailing explanations
        command = re.sub(r'\s+(#.*|//.*|\s*-\s*.*)$', '', command)
        
        # Final cleanup
        command = command.strip()
        
        return command if command else "INVALID"
    
    def _is_valid_windows_command(self, command: str) -> bool:
        """Validate if command is a proper Windows command"""
        if not command or command == "INVALID":
            return False
        
        # List of valid Windows commands
        valid_windows_commands = [
            'dir', 'cd', 'copy', 'move', 'del', 'mkdir', 'rmdir', 'type', 'echo',
            'cls', 'date', 'time', 'tasklist', 'taskkill', 'netstat', 'ipconfig',
            'ping', 'systeminfo', 'tree', 'attrib', 'ren', 'rename', 'xcopy',
            'robocopy', 'findstr', 'find', 'wmic', 'sc', 'net', 'whoami',
            'hostname', 'curl', 'ver', 'set', 'path', 'assoc', 'ftype',
            'query', 'reg', 'schtasks', 'powershell', 'powercfg', 'diskpart',
            'chkdsk', 'sfc', 'dism', 'bcdedit', 'format', 'label', 'vol',
            'fsutil', 'cipher', 'compact', 'expand', 'fc', 'comp', 'replace',
            'subst', 'pushd', 'popd', 'forfiles', 'where', 'choice'
        ]
        
        # Extract command name (first word)
        command_parts = command.split()
        if not command_parts:
            return False
        
        command_name = command_parts[0].lower()
        
        # Handle drive letters (c:, d:, etc.)
        if re.match(r'^[a-z]:$', command_name):
            return True
        
        # Check if it's a valid Windows command
        if command_name in valid_windows_commands:
            return True
        
        # Handle file execution (.exe, .bat, .cmd)
        if command_name.endswith(('.exe', '.bat', '.cmd', '.com')):
            return True
        
        # Handle relative paths (.\program.exe)
        if command_name.startswith('.\\') and '.' in command_name:
            return True
        
        return False
    
    def execute_command(self, command: str) -> bool:
        """
        Execute Windows command with user confirmation
        
        Args:
            command (str): Windows command to execute
            
        Returns:
            bool: True if executed successfully, False otherwise
        """
        if command == "INVALID" or not command:
            print("❌ Invalid command - cannot execute")
            return False
        
        # Show command to user
        print(f"\n📋 Command to execute: {command}")
        
        # Ask for confirmation
        while True:
            confirm = input("Execute this command? (y/n): ").strip().lower()
            if confirm in ['y', 'yes']:
                break
            elif confirm in ['n', 'no']:
                print("❌ Command execution cancelled")
                return False
            else:
                print("Please enter 'y' for yes or 'n' for no")
        
        # Execute command
        try:
            print(f"🚀 Executing: {command}")
            print("-" * 50)
            
            # Use shell=True for Windows CMD commands
            result = subprocess.run(
                command,
                shell=True,
                capture_output=False,  # Show output in real-time
                text=True,
                timeout=30  # 30 second timeout
            )
            
            print("-" * 50)
            if result.returncode == 0:
                print("✅ Command executed successfully")
                return True
            else:
                print(f"⚠️  Command completed with exit code: {result.returncode}")
                return False
                
        except subprocess.TimeoutExpired:
            print("⏰ Command timed out after 30 seconds")
            return False
        except subprocess.CalledProcessError as e:
            print(f"❌ Command failed with error: {e}")
            return False
        except Exception as e:
            print(f"❌ Unexpected error: {e}")
            return False
    
    def interactive_mode(self):
        """Run interactive mode for task conversion and execution"""
        print("\n" + "="*60)
        print("🖥️  Windows Task to Command Converter")
        print("="*60)
        print("Enter tasks in natural language - get Windows commands")
        print("Commands can be executed directly with your confirmation")
        print("Type 'quit' to exit, 'help' for commands")
        print("="*60)
        
        while True:
            try:
                user_input = input("\n💭 Task: ").strip()
                
                if not user_input:
                    continue
                    
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("👋 Goodbye!")
                    break
                    
                if user_input.lower() == 'help':
                    self._show_help()
                    continue
                
                # Convert task to command
                print("🔄 Converting task to command...")
                command = self.convert_task_to_command(user_input)
                
                if command == "INVALID":
                    print("❌ Could not convert task to a valid Windows command")
                    print("💡 Try rephrasing your task or be more specific")
                    continue
                
                # Show the command
                print(f"✅ Generated command: {command}")
                
                # Ask if user wants to execute
                execute = input("🚀 Execute this command? (y/n): ").strip().lower()
                if execute in ['y', 'yes']:
                    self.execute_command(command)
                else:
                    print("📋 Command ready to copy/paste: " + command)
                    
            except KeyboardInterrupt:
                print("\n\n👋 Interrupted by user. Goodbye!")
                break
            except Exception as e:
                print(f"❌ An error occurred: {e}")
    
    def _show_help(self):
        """Show help information"""
        print("\n" + "="*50)
        print("📖 HELP - Windows Task Converter")
        print("="*50)
        print("🔹 Enter tasks in natural language:")
        print("   • 'list all files' → dir")
        print("   • 'copy file.txt to backup.txt' → copy file.txt backup.txt")
        print("   • 'show running processes' → tasklist")
        print("   • 'ping google' → ping google.com")
        print("\n🔹 Special commands:")
        print("   • 'help' - Show this help")
        print("   • 'quit' - Exit the program")
        print("\n🔹 Safety:")
        print("   • All commands require confirmation before execution")
        print("   • Commands timeout after 30 seconds")
        print("   • Only valid Windows commands are generated")
        print("="*50)

def main():
    """Main function"""
    print("Windows Task to Command Converter")
    print("Initializing...")
    
    # Model selection
    models = ["llama3.2:1b", "codellama", "mistral", "llama3", "phi3"]
    print(f"Available models: {', '.join(models)}")
    
    model_choice = input("Enter model name (Enter for llama3.2:1b): ").strip()
    if not model_choice:
        model_choice = "llama3.2:1b"
    
    try:
        # Initialize converter
        converter = WindowsTaskToCommandConverter(model_name=model_choice)
        
        # Test with a few examples
        print("\n🧪 Testing with example tasks:")
        test_tasks = [
            "list all files",
            "show current directory", 
            "display running processes",
            "check network connections"
        ]
        
        for task in test_tasks:
            command = converter.convert_task_to_command(task)
            print(f"✅ '{task}' → {command}")
        
        # Start interactive mode
        converter.interactive_mode()
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\n🔧 Troubleshooting:")
        print("1. Ensure Ollama is running: ollama serve")
        print("2. Check if model exists: ollama list")
        print(f"3. Install model: ollama pull {model_choice}")

if __name__ == "__main__":
    main()