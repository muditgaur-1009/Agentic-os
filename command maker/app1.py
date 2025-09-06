from langchain.prompts import FewShotChatMessagePromptTemplate, ChatPromptTemplate
from langchain_community.chat_models import ChatOllama
from langchain.schema import HumanMessage, AIMessage
from langchain.callbacks import StdOutCallbackHandler
import re
import json
import time
import logging
import platform
import subprocess
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
from functools import wraps
import sqlite3

@dataclass
class CommandResult:
    """Data class for command generation results"""
    task: str
    command: str
    confidence: float
    timestamp: float
    model_used: str
    execution_time: float
    is_valid: bool
    safety_score: float

class TaskToCommandConverter:
    def __init__(self, 
                 model_name: str = "llama3.2:1b", 
                 base_url: str = "http://localhost:11434",
                 cache_enabled: bool = True,
                 safety_checks: bool = True,
                 log_level: str = "INFO"):
        """
        Initialize the enhanced Task to Command converter with Ollama
        
        Args:
            model_name (str): Name of the Ollama model to use
            base_url (str): Ollama server URL
            cache_enabled (bool): Enable response caching
            safety_checks (bool): Enable command safety validation
            log_level (str): Logging level (DEBUG, INFO, WARNING, ERROR)
        """
        
        # Setup logging
        self._setup_logging(log_level)
        self.logger = logging.getLogger(__name__)
        
        # Configuration
        self.model_name = model_name
        self.base_url = base_url
        self.cache_enabled = cache_enabled
        self.safety_checks = safety_checks
        self.os_type = platform.system().lower()
        
        # Initialize cache
        if self.cache_enabled:
            self._init_cache()
        
        # Initialize model with retry logic
        self.llm = self._init_model_with_retry()
        
        # Load OS-specific examples
        self.examples = self._load_os_specific_examples()
        
        # Initialize safety patterns
        self.dangerous_patterns = self._load_dangerous_patterns()
        
        # Build prompt templates
        self._build_prompt_templates()
        
        # Performance tracking
        self.stats = {
            'total_requests': 0,
            'cache_hits': 0,
            'successful_generations': 0,
            'failed_generations': 0,
            'average_response_time': 0.0
        }
    
    def _setup_logging(self, log_level: str):
        """Setup logging configuration"""
        logging.basicConfig(
            level=getattr(logging, log_level.upper()),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('task_converter.log'),
                logging.StreamHandler()
            ]
        )
    
    def _init_cache(self):
        """Initialize SQLite cache for responses"""
        try:
            cache_dir = Path.home() / '.task_converter'
            cache_dir.mkdir(exist_ok=True)
            self.cache_path = cache_dir / 'cache.db'
            
            conn = sqlite3.connect(self.cache_path)
            conn.execute('''
                CREATE TABLE IF NOT EXISTS command_cache (
                    task_hash TEXT PRIMARY KEY,
                    task TEXT,
                    command TEXT,
                    model_name TEXT,
                    confidence REAL,
                    timestamp REAL,
                    os_type TEXT
                )
            ''')
            conn.commit()
            conn.close()
            self.logger.info(f"Cache initialized at {self.cache_path}")
        except Exception as e:
            self.logger.warning(f"Failed to initialize cache: {e}")
            self.cache_enabled = False
    
    def _init_model_with_retry(self, max_retries: int = 3) -> ChatOllama:
        """Initialize Ollama model with retry logic"""
        for attempt in range(max_retries):
            try:
                llm = ChatOllama(
                    model=self.model_name,
                    base_url=self.base_url,
                    temperature=0,
                    num_predict=100,
                    stop=["\n", "```", "Here's", "The command", "You can"],
                    timeout=30
                )
                
                # Test connection
                test_response = llm.invoke("test")
                self.logger.info(f"Successfully connected to Ollama with model {self.model_name}")
                return llm
                
            except Exception as e:
                self.logger.warning(f"Attempt {attempt + 1} failed: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff
                else:
                    raise ConnectionError(f"Failed to connect to Ollama after {max_retries} attempts: {e}")
    
    def _load_os_specific_examples(self) -> List[Dict]:
        """Load examples based on the operating system"""
        base_examples = [
            {"input": "List all files in the current directory", "output": "ls -la"},
            {"input": "Create a new directory called 'projects'", "output": "mkdir projects"},
            {"input": "Copy file.txt to backup.txt", "output": "cp file.txt backup.txt"},
            {"input": "Find all Python files in current directory", "output": "find . -name '*.py'"},
            {"input": "Show current working directory", "output": "pwd"},
            {"input": "Remove a file named oldfile.txt", "output": "rm oldfile.txt"},
            {"input": "Move document.pdf to Documents folder", "output": "mv document.pdf Documents/"},
            {"input": "Check disk usage of current directory", "output": "du -sh ."},
            {"input": "Display first 10 lines of file.txt", "output": "head -n 10 file.txt"},
            {"input": "Search for text 'error' in log.txt", "output": "grep 'error' log.txt"},
            {"input": "Show running processes", "output": "ps aux"},
            {"input": "Create an empty file named test.txt", "output": "touch test.txt"},
            {"input": "Change permissions of script.sh to executable", "output": "chmod +x script.sh"},
            {"input": "Show network connections", "output": "netstat -an"},
            {"input": "Download file from URL", "output": "curl -O https://example.com/file.zip"},
            {"input": "Count lines in file.txt", "output": "wc -l file.txt"},
            {"input": "Show disk space usage", "output": "df -h"},
            {"input": "Archive folder into tar.gz", "output": "tar -czf archive.tar.gz folder/"},
            {"input": "Show file contents", "output": "cat filename"},
            {"input": "Kill process by PID 1234", "output": "kill 1234"}
        ]
        
        # Add OS-specific examples
        if self.os_type == "windows":
            base_examples.extend([
                {"input": "List files in directory", "output": "dir"},
                {"input": "Copy file on Windows", "output": "copy source.txt dest.txt"},
                {"input": "Delete file on Windows", "output": "del filename.txt"},
                {"input": "Show running processes on Windows", "output": "tasklist"}
            ])
        elif self.os_type == "darwin":  # macOS
            base_examples.extend([
                {"input": "Open file with default app", "output": "open filename"},
                {"input": "Show hidden files in Finder", "output": "defaults write com.apple.finder AppleShowAllFiles TRUE"}
            ])
        
        return base_examples
    
    def _load_dangerous_patterns(self) -> List[str]:
        """Load patterns for potentially dangerous commands"""
        return [
            r'rm\s+-rf\s+/',
            r'dd\s+if=.*of=/dev/',
            r'mkfs\.',
            r'fdisk.*',
            r'format\s+c:',
            r'del\s+/s\s+/q\s+c:',
            r'shutdown\s+(-s|-r|-h)',
            r':(){ :|:& };:',  # Fork bomb
            r'curl.*\|\s*sh',
            r'wget.*\|\s*sh',
            r'chmod\s+777\s+/',
            r'chown.*root.*/',
        ]
    
    def _build_prompt_templates(self):
        """Build few-shot and main prompt templates"""
        self.example_prompt = ChatPromptTemplate.from_messages([
            ("human", "{input}"),
            ("ai", "{output}")
        ])
        
        self.few_shot_prompt = FewShotChatMessagePromptTemplate(
            example_prompt=self.example_prompt,
            examples=self.examples[:15]  # Limit examples to avoid token limits
        )
        
        system_prompt = f"""You are a precise command line converter for {self.os_type} systems.

CRITICAL RULES:
1. Output ONLY the command - no explanations, no formatting
2. Use {self._get_os_commands()} commands appropriate for {self.os_type}
3. Commands must be safe and non-destructive
4. If task is unclear/impossible, output: INVALID_TASK
5. No markdown, backticks, or extra text
6. Single line commands only

SAFETY RULES:
- Never output commands that could damage the system
- Avoid recursive deletions without specific confirmation
- Use safe flags and options
- Prefer read operations over write operations when unclear

EXAMPLES OF CORRECT OUTPUT:
ls -la
cp file.txt backup.txt
INVALID_TASK"""

        self.main_prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            self.few_shot_prompt,
            ("human", "{task}")
        ])
    
    def _get_os_commands(self) -> str:
        """Get OS-appropriate command descriptions"""
        if self.os_type == "windows":
            return "Windows command prompt (cmd) and PowerShell"
        elif self.os_type == "darwin":
            return "macOS Terminal and Unix"
        else:
            return "Linux/Unix shell"
    
    def _get_cache_key(self, task: str) -> str:
        """Generate cache key for task"""
        key_string = f"{task}_{self.model_name}_{self.os_type}"
        return hashlib.md5(key_string.encode()).hexdigest()
    
    def _get_from_cache(self, task: str) -> Optional[CommandResult]:
        """Retrieve command from cache if available"""
        if not self.cache_enabled:
            return None
        
        try:
            cache_key = self._get_cache_key(task)
            conn = sqlite3.connect(self.cache_path)
            cursor = conn.cursor()
            
            cursor.execute(
                "SELECT * FROM command_cache WHERE task_hash = ? AND model_name = ? AND os_type = ?",
                (cache_key, self.model_name, self.os_type)
            )
            result = cursor.fetchone()
            conn.close()
            
            if result:
                self.stats['cache_hits'] += 1
                return CommandResult(
                    task=result[1],
                    command=result[2],
                    model_used=result[3],
                    confidence=result[4],
                    timestamp=result[5],
                    execution_time=0.0,
                    is_valid=True,
                    safety_score=1.0
                )
        except Exception as e:
            self.logger.warning(f"Cache retrieval error: {e}")
        
        return None
    
    def _save_to_cache(self, result: CommandResult):
        """Save command result to cache"""
        if not self.cache_enabled:
            return
        
        try:
            cache_key = self._get_cache_key(result.task)
            conn = sqlite3.connect(self.cache_path)
            cursor = conn.cursor()
            
            cursor.execute(
                """INSERT OR REPLACE INTO command_cache 
                   (task_hash, task, command, model_name, confidence, timestamp, os_type)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (cache_key, result.task, result.command, result.model_used, 
                 result.confidence, result.timestamp, self.os_type)
            )
            conn.commit()
            conn.close()
        except Exception as e:
            self.logger.warning(f"Cache save error: {e}")
    
    def _validate_command_safety(self, command: str) -> Tuple[bool, float]:
        """Validate command safety using pattern matching"""
        if not self.safety_checks:
            return True, 1.0
        
        safety_score = 1.0
        is_safe = True
        
        for pattern in self.dangerous_patterns:
            if re.search(pattern, command, re.IGNORECASE):
                safety_score = 0.0
                is_safe = False
                self.logger.warning(f"Potentially dangerous command detected: {command}")
                break
        
        # Additional safety checks
        dangerous_keywords = ['format', 'fdisk', 'mkfs', 'dd if=', 'rm -rf /', 'del /s /q']
        for keyword in dangerous_keywords:
            if keyword.lower() in command.lower():
                safety_score = min(safety_score, 0.3)
                if keyword in ['format', 'fdisk', 'rm -rf /']:
                    is_safe = False
        
        return is_safe, safety_score
    
    def _calculate_confidence(self, command: str, task: str) -> float:
        """Calculate confidence score for the generated command"""
        confidence = 1.0
        
        # Check if command is valid format
        if not command or command == "INVALID_TASK":
            return 0.0
        
        # Check for common patterns that indicate uncertainty
        uncertainty_patterns = [
            "might", "could", "perhaps", "maybe", "possibly",
            "not sure", "unclear", "ambiguous"
        ]
        
        for pattern in uncertainty_patterns:
            if pattern in command.lower():
                confidence *= 0.5
        
        # Check command structure
        if len(command.split()) < 1:
            confidence *= 0.3
        
        # Check for valid command names
        valid_commands = [
            'ls', 'cd', 'pwd', 'mkdir', 'rmdir', 'cp', 'mv', 'rm', 'touch',
            'cat', 'less', 'more', 'head', 'tail', 'grep', 'find', 'locate',
            'chmod', 'chown', 'ps', 'kill', 'top', 'htop', 'df', 'du',
            'tar', 'gzip', 'zip', 'unzip', 'curl', 'wget', 'ssh', 'scp',
            'git', 'nano', 'vim', 'emacs'
        ]
        
        command_name = command.split()[0].lower()
        if command_name not in valid_commands and not command_name.startswith('./'):
            confidence *= 0.7
        
        return confidence
    
    def convert_task_to_command(self, task: str) -> CommandResult:
        """
        Convert a user task description into a command line command
        
        Args:
            task (str): The user's task description
            
        Returns:
            CommandResult: Complete result with command and metadata
        """
        start_time = time.time()
        self.stats['total_requests'] += 1
        
        # Check cache first
        cached_result = self._get_from_cache(task)
        if cached_result:
            self.logger.info(f"Cache hit for task: {task}")
            return cached_result
        
        try:
            # Generate the response using the few-shot prompt
            response = self.llm.invoke(self.main_prompt.format_messages(task=task))
            
            # Clean and extract command
            command = self._clean_command(response.content)
            
            # Validate safety
            is_safe, safety_score = self._validate_command_safety(command)
            
            if not is_safe:
                command = "UNSAFE_COMMAND_BLOCKED"
            
            # Calculate confidence
            confidence = self._calculate_confidence(command, task)
            
            # Create result
            execution_time = time.time() - start_time
            result = CommandResult(
                task=task,
                command=command,
                confidence=confidence,
                timestamp=time.time(),
                model_used=self.model_name,
                execution_time=execution_time,
                is_valid=command != "INVALID_TASK" and command != "UNSAFE_COMMAND_BLOCKED",
                safety_score=safety_score
            )
            
            # Update statistics
            if result.is_valid:
                self.stats['successful_generations'] += 1
            else:
                self.stats['failed_generations'] += 1
            
            # Update average response time
            self.stats['average_response_time'] = (
                (self.stats['average_response_time'] * (self.stats['total_requests'] - 1) + execution_time) 
                / self.stats['total_requests']
            )
            
            # Save to cache
            self._save_to_cache(result)
            
            self.logger.info(f"Generated command for '{task}': {command} (confidence: {confidence:.2f})")
            return result
            
        except Exception as e:
            self.stats['failed_generations'] += 1
            self.logger.error(f"Error generating command for '{task}': {e}")
            
            return CommandResult(
                task=task,
                command=f"ERROR: {str(e)}",
                confidence=0.0,
                timestamp=time.time(),
                model_used=self.model_name,
                execution_time=time.time() - start_time,
                is_valid=False,
                safety_score=0.0
            )
    
    def _clean_command(self, command: str) -> str:
        """Enhanced command cleaning with better regex patterns"""
        if not command:
            return "INVALID_TASK"
        
        # Remove common prefixes
        prefixes = [
            r'^(Here\'s|Here is|You can use|The command is|Command:|Try:|To do this:|Execute:)\s*',
            r'^(```\w*\n?)',
            r'^(`)',
        ]
        
        for prefix in prefixes:
            command = re.sub(prefix, '', command, flags=re.IGNORECASE | re.MULTILINE)
        
        # Remove markdown and formatting
        command = re.sub(r'```.*?```', '', command, flags=re.DOTALL)
        command = re.sub(r'`([^`]+)`', r'\1', command)
        
        # Take only the first line and remove trailing explanations
        lines = command.strip().split('\n')
        if lines:
            command = lines[0].strip()
        
        # Remove trailing explanations
        command = re.sub(r'\s+(#.*|//.*|\s*-\s*.*)$', '', command)
        
        # Final cleanup
        command = command.strip()
        
        if not command or len(command) > 200:  # Sanity check for command length
            return "INVALID_TASK"
        
        return command
    
    def batch_convert(self, tasks: List[str]) -> List[CommandResult]:
        """Convert multiple tasks with parallel processing support"""
        results = []
        for task in tasks:
            result = self.convert_task_to_command(task)
            results.append(result)
        return results
    
    def get_statistics(self) -> Dict:
        """Get performance and usage statistics"""
        cache_hit_rate = (self.stats['cache_hits'] / max(self.stats['total_requests'], 1)) * 100
        success_rate = (self.stats['successful_generations'] / max(self.stats['total_requests'], 1)) * 100
        
        return {
            **self.stats,
            'cache_hit_rate': cache_hit_rate,
            'success_rate': success_rate,
            'model_name': self.model_name,
            'os_type': self.os_type,
            'cache_enabled': self.cache_enabled,
            'safety_checks': self.safety_checks
        }
    
    def clear_cache(self):
        """Clear the command cache"""
        if self.cache_enabled:
            try:
                conn = sqlite3.connect(self.cache_path)
                conn.execute("DELETE FROM command_cache")
                conn.commit()
                conn.close()
                self.logger.info("Cache cleared successfully")
            except Exception as e:
                self.logger.error(f"Failed to clear cache: {e}")
    
    def export_cache(self, filepath: str):
        """Export cache to JSON file"""
        if not self.cache_enabled:
            return
        
        try:
            conn = sqlite3.connect(self.cache_path)
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM command_cache")
            results = cursor.fetchall()
            conn.close()
            
            cache_data = []
            for row in results:
                cache_data.append({
                    'task_hash': row[0],
                    'task': row[1],
                    'command': row[2],
                    'model_name': row[3],
                    'confidence': row[4],
                    'timestamp': row[5],
                    'os_type': row[6]
                })
            
            with open(filepath, 'w') as f:
                json.dump(cache_data, f, indent=2)
            
            self.logger.info(f"Cache exported to {filepath}")
        except Exception as e:
            self.logger.error(f"Failed to export cache: {e}")

def main():
    """Enhanced main function with comprehensive testing"""
    print("Enhanced Task to Command Line Converter (Ollama)")
    print("=" * 55)
    
    # Model selection with validation
    available_models = ["llama3.2:1b", "codellama", "mistral", "llama3", "phi3", "gemma"]
    print(f"Available models: {', '.join(available_models)}")
    
    while True:
        model_choice = input("Enter model name (or press Enter for llama3.2:1b): ").strip()
        if not model_choice:
            model_choice = "llama3.2:1b"
        
        if model_choice in available_models:
            break
        else:
            print(f"Invalid model. Please choose from: {', '.join(available_models)}")
    
    # Configuration options
    cache_enabled = input("Enable caching? (Y/n): ").strip().lower() != 'n'
    safety_checks = input("Enable safety checks? (Y/n): ").strip().lower() != 'n'
    log_level = input("Log level (DEBUG/INFO/WARNING/ERROR) [INFO]: ").strip().upper() or "INFO"
    
    try:
        print(f"\nInitializing with model: {model_choice}")
        converter = TaskToCommandConverter(
            model_name=model_choice,
            cache_enabled=cache_enabled,
            safety_checks=safety_checks,
            log_level=log_level
        )
        
        print("✓ Converter initialized successfully!")
        
        # Show current configuration
        stats = converter.get_statistics()
        print(f"\nConfiguration:")
        print(f"- Model: {stats['model_name']}")
        print(f"- OS: {stats['os_type']}")
        print(f"- Cache: {'Enabled' if stats['cache_enabled'] else 'Disabled'}")
        print(f"- Safety checks: {'Enabled' if stats['safety_checks'] else 'Disabled'}")
        
        # Test examples
        test_tasks = [
            "Show all hidden files",
            "Create backup of important.txt",
            "Find large files over 100MB",
            "Monitor system resources",
            "Search for TODO comments in code",
            "Compress logs folder",
            "Show network interfaces",
            "List recently modified files"
        ]
        
        print(f"\nTesting with example tasks:")
        print("-" * 40)
        
        for task in test_tasks:
            result = converter.convert_task_to_command(task)
            status = "✓" if result.is_valid else "✗"
            safety = f"(Safety: {result.safety_score:.1f})" if converter.safety_checks else ""
            print(f"{status} {task}")
            print(f"    Command: {result.command}")
            print(f"    Confidence: {result.confidence:.2f} {safety}")
            print()
        
        # Show statistics
        final_stats = converter.get_statistics()
        print("Performance Statistics:")
        print(f"- Total requests: {final_stats['total_requests']}")
        print(f"- Success rate: {final_stats['success_rate']:.1f}%")
        print(f"- Cache hit rate: {final_stats['cache_hit_rate']:.1f}%")
        print(f"- Average response time: {final_stats['average_response_time']:.3f}s")
        
        # Interactive mode
        print("\nInteractive Mode - Enter tasks (type 'quit', 'stats', or 'help'):")
        print("=" * 55)
        
        while True:
            user_input = input("\nTask: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                break
            elif user_input.lower() == 'stats':
                current_stats = converter.get_statistics()
                print(json.dumps(current_stats, indent=2))
                continue
            elif user_input.lower() == 'help':
                print("Commands:")
                print("- Enter any task to convert to command")
                print("- 'stats' - Show performance statistics")
                print("- 'quit' - Exit the program")
                continue
            
            if user_input:
                result = converter.convert_task_to_command(user_input)
                
                print(f"Command: {result.command}")
                if converter.safety_checks and result.safety_score < 1.0:
                    print(f"⚠️  Safety score: {result.safety_score:.2f}")
                if result.confidence < 0.8:
                    print(f"⚠️  Low confidence: {result.confidence:.2f}")
                print(f"Generated in {result.execution_time:.3f}s")
        
        # Final statistics
        final_stats = converter.get_statistics()
        print(f"\nFinal Statistics:")
        print(f"Total requests processed: {final_stats['total_requests']}")
        print(f"Success rate: {final_stats['success_rate']:.1f}%")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure Ollama is running: ollama serve")
        print("2. Check if model is installed: ollama list")
        print(f"3. Install model if needed: ollama pull {model_choice}")

if __name__ == "__main__":
    main()