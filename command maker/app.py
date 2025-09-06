from langchain.prompts import FewShotChatMessagePromptTemplate, ChatPromptTemplate
from langchain_community.llms import Ollama
from langchain_community.chat_models import ChatOllama
from langchain.schema import HumanMessage, AIMessage
import re

class TaskToCommandConverter:
    def __init__(self, model_name="llama3.2:1b", base_url="http://localhost:11434"):
        """
        Initialize the Task to Command converter with Ollama
        
        Args:
            model_name (str): Name of the Ollama model to use (e.g., 'llama3.2:1b')
            base_url (str): Ollama server URL
        """
        
        # Initialize the Ollama chat model
        self.llm = ChatOllama(
            model=model_name,
            base_url=base_url,
            temperature=0,  # Low temperature for consistent command generation
            num_predict=50,  # Limit response length
            stop=["\n", "```"]  # Stop tokens to ensure only command is generated
        )
        
        # Define few-shot examples for training the model
        self.examples = [
            {
                "input": "List all files in the current directory",
                "output": "ls -la"
            },
            {
                "input": "Create a new directory called 'projects'",
                "output": "mkdir projects"
            },
            {
                "input": "Copy file.txt to backup.txt",
                "output": "cp file.txt backup.txt"
            },
            {
                "input": "Find all Python files in current directory",
                "output": "find . -name '*.py'"
            },
            {
                "input": "Show current working directory",
                "output": "pwd"
            },
            {
                "input": "Remove a file named oldfile.txt",
                "output": "rm oldfile.txt"
            },
            {
                "input": "Move document.pdf to Documents folder",
                "output": "mv document.pdf Documents/"
            },
            {
                "input": "Check disk usage of current directory",
                "output": "du -sh ."
            },
            {
                "input": "Display first 10 lines of file.txt",
                "output": "head -n 10 file.txt"
            },
            {
                "input": "Search for text 'error' in log.txt",
                "output": "grep 'error' log.txt"
            },
            {
                "input": "Show running processes",
                "output": "ps aux"
            },
            {
                "input": "Create an empty file named test.txt",
                "output": "touch test.txt"
            },
            {
                "input": "Change permissions of script.sh to executable",
                "output": "chmod +x script.sh"
            },
            {
                "input": "Show network connections",
                "output": "netstat -an"
            },
            {
                "input": "Download a file from URL https://example.com/file.zip",
                "output": "curl -O https://example.com/file.zip"
            },
            {
                "input": "Count lines in file.txt",
                "output": "wc -l file.txt"
            },
            {
                "input": "Show disk space usage",
                "output": "df -h"
            },
            {
                "input": "Archive folder into tar.gz",
                "output": "tar -czf archive.tar.gz folder/"
            },
            {
                "input": "Show file contents",
                "output": "cat filename"
            },
            {
                "input": "Kill process by PID 1234",
                "output": "kill 1234"
            }
        ]
        
        # Create the few-shot prompt template
        self.example_prompt = ChatPromptTemplate.from_messages([
            ("human", "{input}"),
            ("ai", "{output}")
        ])
        
        self.few_shot_prompt = FewShotChatMessagePromptTemplate(
            example_prompt=self.example_prompt,
            examples=self.examples
        )
        
        # Create the main prompt template with very strict rules
        self.main_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a precise command line converter. You convert user tasks into single executable commands.

ABSOLUTE RULES - NO EXCEPTIONS:
1. Output ONLY the command - nothing else
2. NO explanations, descriptions, or extra words
3. NO markdown, backticks, or formatting
4. NO newlines - single line only
5. Use standard Unix/Linux commands
6. If task is unclear, output: INVALID_TASK
7. Commands must be safe and executable

CORRECT EXAMPLES:
User: "list files" → ls -la
User: "copy file" → cp source.txt dest.txt
User: "impossible task" → INVALID_TASK

WRONG EXAMPLES (DO NOT DO):
- "Here's the command: ls -la"
- "```ls -la```"
- "You can use: ls -la"
- "ls -la\nThis command lists files"

Remember: ONLY output the raw command."""),
            self.few_shot_prompt,
            ("human", "{task}")
        ])
    
    def convert_task_to_command(self, task):
        """
        Convert a user task description into a command line command
        
        Args:
            task (str): The user's task description
            
        Returns:
            str: The executable command line command
        """
        try:
            # Generate the response using the few-shot prompt
            response = self.llm.invoke(self.main_prompt.format_messages(task=task))
            
            # Extract only the command from the response
            command = response.content.strip()
            
            # Clean up any potential formatting issues
            command = self._clean_command(command)
            
            return command
            
        except Exception as e:
            return f"ERROR: Failed to connect to Ollama - {str(e)}"
    
    def _clean_command(self, command):
        """
        Clean and validate the generated command
        
        Args:
            command (str): The raw command from the model
            
        Returns:
            str: The cleaned command
        """
        # Remove any markdown formatting
        command = re.sub(r'```.*?```', '', command, flags=re.DOTALL)
        command = re.sub(r'`([^`]+)`', r'\1', command)
        
        # Remove explanatory text patterns
        command = re.sub(r'^(Here\'s|Here is|You can use|The command is|Command:|Try:)\s*', '', command, flags=re.IGNORECASE)
        
        # Remove any extra whitespace and newlines
        command = command.strip().split('\n')[0]
        
        # Remove any trailing explanations after the command
        command = re.sub(r'\s+(#.*|//.*|\|.*explanation.*)', '', command, flags=re.IGNORECASE)
        
        return command.strip()
    
    def batch_convert(self, tasks):
        """
        Convert multiple tasks to commands
        
        Args:
            tasks (list): List of task descriptions
            
        Returns:
            dict: Dictionary mapping tasks to commands
        """
        results = {}
        for task in tasks:
            results[task] = self.convert_task_to_command(task)
        return results
    
    def test_connection(self):
        """
        Test connection to Ollama server
        
        Returns:
            bool: True if connection successful, False otherwise
        """
        try:
            response = self.llm.invoke("test")
            return True
        except Exception as e:
            print(f"Connection to Ollama failed: {e}")
            return False

def main():
    """
    Example usage of the Task to Command converter with Ollama
    """
    print("Task to Command Line Converter (Ollama)")
    print("=" * 45)
    
    # Initialize the converter with different model options
    print("Available models: gpt-oss:20b, codellama, mistral, llama3, phi3")
    model_choice = "llama3.2:1b"
    
    if not model_choice:
        model_choice = "llama3.2:1b"
    
    print(f"Initializing with model: {model_choice}")
    converter = TaskToCommandConverter(model_name=model_choice)
    
    # Test connection
    if not converter.test_connection():
        print("\nERROR: Cannot connect to Ollama!")
        print("Make sure Ollama is running with: ollama serve")
        print(f"And that the model '{model_choice}' is installed: ollama pull {model_choice}")
        return
    
    print("✓ Connected to Ollama successfully!")
    
    # Example tasks
    test_tasks = [
        "Show all hidden files in the current directory",
        "Create a backup of config.json",
        "Find all log files modified in the last 7 days",
        "Check the size of the Downloads folder",
        "Compress all txt files into archive.tar.gz",
        "Show the last 20 lines of error.log",
        "Count the number of lines in all Python files",
        "Display system memory usage",
        "Search for 'TODO' in all files"
    ]
    
    print(f"\nTesting with {len(test_tasks)} example tasks:")
    print("-" * 45)
    
    # Test batch conversion
    for i, task in enumerate(test_tasks, 1):
        print(f"{i}. Task: {task}")
        command = converter.convert_task_to_command(task)
        print(f"   Command: {command}")
        print()
    
    # Interactive mode
    print("Interactive Mode - Enter your tasks (type 'quit' to exit):")
    print("=" * 45)
    
    while True:
        user_task = input("\nTask: ").strip()
        if user_task.lower() in ['quit', 'exit', 'q']:
            break
        
        if user_task:
            command = converter.convert_task_to_command(user_task)
            print(f"Command: {command}")

if __name__ == "__main__":
    # Setup instructions
    print("SETUP INSTRUCTIONS:")
    print("1. Install Ollama: https://ollama.ai/")
    print("2. Start Ollama server: ollama serve")
    print("3. Pull a model: ollama pull gpt-oss:20b")
    print("4. Install dependencies: pip install langchain langchain-community")
    print("=" * 60)
    
    main()