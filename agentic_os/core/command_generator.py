"""
Command Generator Module

This module provides AI-powered command generation from natural language
using various LLM providers like Ollama, OpenAI, and Anthropic.
"""

import json
import time
import re
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass
from loguru import logger

from ..utils.config import get_llm_config
from ..utils.logger import get_structured_logger
from ..utils.os_detector import os_detector


@dataclass
class CommandResult:
    """Result of command generation."""
    command: str
    explanation: str
    confidence: float
    risk_score: float
    requires_admin: bool
    platform: str
    alternatives: List[str] = None


class OllamaGenerator:
    """Ollama-based command generator."""
    
    def __init__(self, model: str = "llama2", url: str = "http://localhost:11434"):
        """
        Initialize Ollama generator.
        
        Args:
            model: Ollama model name
            url: Ollama server URL
        """
        self.model = model
        self.url = url
        self.logger = get_structured_logger()
        
        # Test connection
        self._test_connection()
    
    def _test_connection(self) -> None:
        """Test connection to Ollama server."""
        try:
            import requests
            response = requests.get(f"{self.url}/api/tags", timeout=5)
            if response.status_code == 200:
                logger.info(f"Connected to Ollama server at {self.url}")
            else:
                logger.warning(f"Ollama server responded with status {response.status_code}")
        except Exception as e:
            logger.error(f"Failed to connect to Ollama server: {e}")
            raise
    
    def generate_command(self, user_input: str, context: Dict[str, Any] = None) -> CommandResult:
        """
        Generate command using Ollama.
        
        Args:
            user_input: Natural language input
            context: Additional context information
            
        Returns:
            CommandResult with generated command and metadata
        """
        try:
            start_time = time.time()
            
            # Build prompt
            prompt = self._build_prompt(user_input, context)
            
            # Generate response
            response = self._call_ollama(prompt)
            
            # Parse response
            command_result = self._parse_response(response, user_input)
            
            end_time = time.time()
            response_time = end_time - start_time
            
            # Log the interaction
            self.logger.log_llm_interaction(
                prompt=prompt,
                response=response,
                model=self.model,
                tokens_used=len(prompt.split()),  # Approximate
                response_time=response_time
            )
            
            return command_result
            
        except Exception as e:
            logger.error(f"Error generating command with Ollama: {e}")
            raise
    
    def _build_prompt(self, user_input: str, context: Dict[str, Any] = None) -> str:
        """Build the prompt for command generation."""
        os_info = os_detector.get_os_info()
        os_commands = os_detector.get_os_specific_commands()
        
        prompt = f"""You are an expert system administrator and command-line expert. Your task is to convert natural language requests into safe and appropriate shell commands.

Current System Information:
- Operating System: {os_info.name} {os_info.version}
- Architecture: {os_info.architecture}
- Shell: {os_info.shell_type.value}
- User Home: {os_info.user_home}
- Is Admin: {os_info.is_admin}

Available OS-specific commands:
{json.dumps(os_commands, indent=2)}

IMPORTANT SAFETY RULES:
1. NEVER generate commands that could destroy data (rm -rf /, format, etc.)
2. NEVER generate commands that require admin privileges unless explicitly requested
3. Always prefer safe alternatives to destructive operations
4. Use appropriate commands for the detected operating system
5. Provide clear explanations for what the command does

User Request: "{user_input}"

Please respond in the following JSON format:
{{
    "command": "the actual shell command",
    "explanation": "what this command does",
    "confidence": 0.95,
    "risk_score": 0.1,
    "requires_admin": false,
    "platform": "{os_info.os_type.value}",
    "alternatives": ["alternative command 1", "alternative command 2"]
}}

Only respond with valid JSON. Do not include any other text."""

        if context:
            prompt += f"\n\nAdditional Context: {json.dumps(context, indent=2)}"
        
        return prompt
    
    def _call_ollama(self, prompt: str) -> str:
        """Call Ollama API."""
        try:
            import requests
            
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "top_p": 0.9,
                    "num_predict": 1000
                }
            }
            
            response = requests.post(
                f"{self.url}/api/generate",
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                return result.get("response", "").strip()
            else:
                raise Exception(f"Ollama API error: {response.status_code}")
                
        except Exception as e:
            logger.error(f"Error calling Ollama API: {e}")
            raise
    
    def _parse_response(self, response: str, user_input: str) -> CommandResult:
        """Parse Ollama response into CommandResult."""
        try:
            # Try to extract JSON from response
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
            else:
                # Fallback parsing
                data = self._fallback_parse(response)
            
            return CommandResult(
                command=data.get("command", ""),
                explanation=data.get("explanation", ""),
                confidence=float(data.get("confidence", 0.5)),
                risk_score=float(data.get("risk_score", 0.5)),
                requires_admin=bool(data.get("requires_admin", False)),
                platform=data.get("platform", "unknown"),
                alternatives=data.get("alternatives", [])
            )
            
        except Exception as e:
            logger.error(f"Error parsing Ollama response: {e}")
            # Return safe fallback
            return CommandResult(
                command="echo 'Command generation failed'",
                explanation="Failed to generate command from input",
                confidence=0.0,
                risk_score=1.0,
                requires_admin=False,
                platform="unknown"
            )
    
    def _fallback_parse(self, response: str) -> Dict[str, Any]:
        """Fallback parsing for non-JSON responses."""
        # Try to extract command from response
        lines = response.split('\n')
        command = ""
        explanation = ""
        
        for line in lines:
            line = line.strip()
            if line.startswith('```') or line.startswith('`'):
                # Extract command from code blocks
                command = line.strip('`').strip()
                break
            elif line and not line.startswith('#') and not line.startswith('//'):
                # First non-comment line might be the command
                if not command:
                    command = line
        
        return {
            "command": command or "echo 'No command generated'",
            "explanation": explanation or "Command extracted from response",
            "confidence": 0.3,
            "risk_score": 0.5,
            "requires_admin": False,
            "platform": os_detector.get_os_type().value
        }


class OpenAIGenerator:
    """OpenAI-based command generator."""
    
    def __init__(self, api_key: str, model: str = "gpt-3.5-turbo"):
        """
        Initialize OpenAI generator.
        
        Args:
            api_key: OpenAI API key
            model: OpenAI model name
        """
        self.api_key = api_key
        self.model = model
        self.logger = get_structured_logger()
        
        # Initialize OpenAI client
        self._init_client()
    
    def _init_client(self) -> None:
        """Initialize OpenAI client."""
        try:
            import openai
            self.client = openai.OpenAI(api_key=self.api_key)
            logger.info(f"OpenAI client initialized with model {self.model}")
        except ImportError:
            logger.error("OpenAI not installed. Install with: pip install openai")
            raise
        except Exception as e:
            logger.error(f"Error initializing OpenAI client: {e}")
            raise
    
    def generate_command(self, user_input: str, context: Dict[str, Any] = None) -> CommandResult:
        """
        Generate command using OpenAI.
        
        Args:
            user_input: Natural language input
            context: Additional context information
            
        Returns:
            CommandResult with generated command and metadata
        """
        try:
            start_time = time.time()
            
            # Build messages
            messages = self._build_messages(user_input, context)
            
            # Generate response
            response = self._call_openai(messages)
            
            # Parse response
            command_result = self._parse_response(response, user_input)
            
            end_time = time.time()
            response_time = end_time - start_time
            
            # Log the interaction
            self.logger.log_llm_interaction(
                prompt=str(messages),
                response=response,
                model=self.model,
                tokens_used=len(str(messages).split()),  # Approximate
                response_time=response_time
            )
            
            return command_result
            
        except Exception as e:
            logger.error(f"Error generating command with OpenAI: {e}")
            raise
    
    def _build_messages(self, user_input: str, context: Dict[str, Any] = None) -> List[Dict[str, str]]:
        """Build messages for OpenAI API."""
        os_info = os_detector.get_os_info()
        os_commands = os_detector.get_os_specific_commands()
        
        system_message = f"""You are an expert system administrator and command-line expert. Convert natural language requests into safe and appropriate shell commands.

Current System:
- OS: {os_info.name} {os_info.version}
- Shell: {os_info.shell_type.value}
- Is Admin: {os_info.is_admin}

Available commands: {json.dumps(os_commands)}

SAFETY RULES:
- Never generate destructive commands
- Prefer safe alternatives
- Use OS-appropriate commands
- Provide clear explanations

Respond with JSON only:
{{
    "command": "shell command",
    "explanation": "what it does",
    "confidence": 0.95,
    "risk_score": 0.1,
    "requires_admin": false,
    "platform": "{os_info.os_type.value}",
    "alternatives": ["alt1", "alt2"]
}}"""

        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_input}
        ]
        
        if context:
            messages.append({
                "role": "user", 
                "content": f"Context: {json.dumps(context)}"
            })
        
        return messages
    
    def _call_openai(self, messages: List[Dict[str, str]]) -> str:
        """Call OpenAI API."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.1,
                max_tokens=1000
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            logger.error(f"Error calling OpenAI API: {e}")
            raise
    
    def _parse_response(self, response: str, user_input: str) -> CommandResult:
        """Parse OpenAI response into CommandResult."""
        try:
            # Extract JSON from response
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
            else:
                data = self._fallback_parse(response)
            
            return CommandResult(
                command=data.get("command", ""),
                explanation=data.get("explanation", ""),
                confidence=float(data.get("confidence", 0.5)),
                risk_score=float(data.get("risk_score", 0.5)),
                requires_admin=bool(data.get("requires_admin", False)),
                platform=data.get("platform", "unknown"),
                alternatives=data.get("alternatives", [])
            )
            
        except Exception as e:
            logger.error(f"Error parsing OpenAI response: {e}")
            return CommandResult(
                command="echo 'Command generation failed'",
                explanation="Failed to generate command from input",
                confidence=0.0,
                risk_score=1.0,
                requires_admin=False,
                platform="unknown"
            )
    
    def _fallback_parse(self, response: str) -> Dict[str, Any]:
        """Fallback parsing for non-JSON responses."""
        lines = response.split('\n')
        command = ""
        
        for line in lines:
            line = line.strip()
            if line and not line.startswith('#') and not line.startswith('//'):
                command = line
                break
        
        return {
            "command": command or "echo 'No command generated'",
            "explanation": "Command extracted from response",
            "confidence": 0.3,
            "risk_score": 0.5,
            "requires_admin": False,
            "platform": os_detector.get_os_type().value
        }


class CommandGenerator:
    """
    Main command generator that manages different LLM providers.
    
    Provides a unified interface for generating OS commands from
    natural language using various LLM providers.
    """
    
    def __init__(self, provider: str = "ollama"):
        """
        Initialize the command generator.
        
        Args:
            provider: LLM provider to use (ollama, openai, anthropic)
        """
        self.config = get_llm_config()
        self.provider = provider or self.config.provider
        self.logger = get_structured_logger()
        
        # Initialize LLM provider
        self._llm_provider = self._initialize_provider()
        
        logger.info(f"Command generator initialized with provider: {self.provider}")
    
    def _initialize_provider(self):
        """Initialize the specified LLM provider."""
        if self.provider == "ollama":
            return OllamaGenerator(
                model=self.config.model,
                url=self.config.ollama_url
            )
        elif self.provider == "openai":
            if not self.config.openai_api_key:
                raise ValueError("OpenAI API key not configured")
            return OpenAIGenerator(
                api_key=self.config.openai_api_key,
                model=self.config.model
            )
        elif self.provider == "anthropic":
            # TODO: Implement Anthropic Claude
            raise NotImplementedError("Anthropic Claude not yet implemented")
        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")
    
    def generate_command(self, user_input: str, context: Dict[str, Any] = None) -> CommandResult:
        """
        Generate command from natural language input.
        
        Args:
            user_input: Natural language input
            context: Additional context information
            
        Returns:
            CommandResult with generated command and metadata
        """
        try:
            # Validate input
            if not user_input or not user_input.strip():
                raise ValueError("User input cannot be empty")
            
            # Generate command
            result = self._llm_provider.generate_command(user_input, context)
            
            # Post-process result
            result = self._post_process_result(result, user_input)
            
            logger.info(f"Generated command: {result.command}")
            logger.info(f"Explanation: {result.explanation}")
            
            return result
            
        except Exception as e:
            logger.error(f"Error generating command: {e}")
            raise
    
    def _post_process_result(self, result: CommandResult, user_input: str) -> CommandResult:
        """Post-process the generated command result."""
        # Validate command
        if not result.command or result.command.strip() == "":
            result.command = "echo 'No command generated'"
            result.confidence = 0.0
        
        # Clean up command
        result.command = result.command.strip()
        
        # Remove code block markers
        result.command = re.sub(r'^```\w*\n?', '', result.command)
        result.command = re.sub(r'\n?```$', '', result.command)
        
        # Remove leading/trailing backticks
        result.command = result.command.strip('`')
        
        # Validate platform compatibility
        current_platform = os_detector.get_os_type().value
        if result.platform != current_platform:
            logger.warning(f"Generated command for {result.platform} but running on {current_platform}")
        
        # Adjust risk score based on command content
        result.risk_score = self._calculate_risk_score(result.command)
        
        # Check if command requires admin privileges
        result.requires_admin = self._check_admin_required(result.command)
        
        return result
    
    def _calculate_risk_score(self, command: str) -> float:
        """Calculate risk score for a command."""
        risk_score = 0.0
        
        # Check for dangerous patterns
        dangerous_patterns = [
            (r'rm\s+-rf\s+/', 1.0),
            (r'del\s+/s\s+/q\s+c:\\', 1.0),
            (r'format\s+', 0.9),
            (r'dd\s+if=/dev/zero', 0.9),
            (r'mkfs\.', 0.8),
            (r'fdisk\s+', 0.8),
            (r'parted\s+', 0.8),
            (r'shutdown\s+', 0.7),
            (r'halt\s+', 0.7),
            (r'reboot\s+', 0.7),
            (r'kill\s+-9', 0.6),
            (r'taskkill\s+/f', 0.6),
            (r'chmod\s+777', 0.5),
            (r'chown\s+root', 0.5)
        ]
        
        for pattern, risk in dangerous_patterns:
            if re.search(pattern, command, re.IGNORECASE):
                risk_score = max(risk_score, risk)
        
        return risk_score
    
    def _check_admin_required(self, command: str) -> bool:
        """Check if command requires administrative privileges."""
        admin_patterns = [
            r'^sudo\s+',
            r'net\s+user',
            r'net\s+localgroup',
            r'sc\s+',
            r'reg\s+',
            r'wmic\s+',
            r'systemctl\s+',
            r'service\s+',
            r'iptables\s+',
            r'ufw\s+',
            r'firewall-cmd\s+'
        ]
        
        for pattern in admin_patterns:
            if re.search(pattern, command, re.IGNORECASE):
                return True
        
        return False
    
    def get_available_providers(self) -> List[str]:
        """Get list of available LLM providers."""
        providers = ["ollama"]
        
        try:
            import openai
            providers.append("openai")
        except ImportError:
            pass
        
        # TODO: Add Anthropic when implemented
        # providers.append("anthropic")
        
        return providers
    
    def switch_provider(self, provider: str) -> None:
        """
        Switch to a different LLM provider.
        
        Args:
            provider: New LLM provider to use
        """
        if provider not in self.get_available_providers():
            raise ValueError(f"Unsupported provider: {provider}")
        
        self.provider = provider
        self._llm_provider = self._initialize_provider()
        logger.info(f"Switched to LLM provider: {provider}")


# Convenience functions
def create_command_generator(provider: str = "ollama") -> CommandGenerator:
    """Create a command generator instance."""
    return CommandGenerator(provider)


def generate_command(user_input: str, provider: str = "ollama", 
                    context: Dict[str, Any] = None) -> CommandResult:
    """Generate a command from natural language input."""
    generator = CommandGenerator(provider)
    return generator.generate_command(user_input, context)
