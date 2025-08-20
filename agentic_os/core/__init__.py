"""
Core Module for Agentic Network Helper

This module provides the main AgenticHelper class that integrates
speech recognition, command generation, and execution capabilities.
"""

import time
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass
from loguru import logger

from .speech_handler import SpeechHandler
from .command_generator import CommandGenerator, CommandResult
from .executor import CommandExecutor, ExecutionResult
from ..utils.config import get_config, get_safety_config
from ..utils.logger import get_structured_logger
from ..utils.os_detector import os_detector
from .agentic_helper import AgenticHelper, AgenticResult, create_agentic_helper, quick_execute, quick_listen_and_execute

__all__ = [
    "AgenticHelper",
    "AgenticResult", 
    "create_agentic_helper",
    "quick_execute",
    "quick_listen_and_execute"
]


@dataclass
class AgenticResult:
    """Result of agentic operation."""
    user_input: str
    transcribed_text: str
    generated_command: str
    execution_result: ExecutionResult
    confidence: float
    success: bool
    error_message: Optional[str] = None


class AgenticHelper:
    """
    Main Agentic Network Helper class.
    
    Integrates speech recognition, command generation, and execution
    to provide a complete agentic system for OS operations.
    """
    
    def __init__(self, config_file: str = None):
        """
        Initialize the Agentic Helper.
        
        Args:
            config_file: Optional path to configuration file
        """
        # Initialize configuration
        self.config = get_config()
        if config_file:
            # TODO: Load custom config file
            pass
        
        # Initialize logging
        self.logger = get_structured_logger()
        
        # Initialize components
        self.speech_handler = SpeechHandler()
        self.command_generator = CommandGenerator()
        self.executor = CommandExecutor()
        
        # Initialize safety settings
        self.safety_config = get_safety_config()
        
        # Session state
        self.session_history = []
        self.current_context = {}
        
        logger.info("Agentic Helper initialized successfully")
    
    def listen_and_execute(self, timeout: Optional[int] = None) -> AgenticResult:
        """
        Listen for speech input and execute the corresponding command.
        
        Args:
            timeout: Recording timeout in seconds
            
        Returns:
            AgenticResult with complete operation details
        """
        try:
            # Step 1: Listen and transcribe
            logger.info("Listening for speech input...")
            transcribed_text, confidence = self.speech_handler.listen_and_transcribe(timeout)
            
            if not transcribed_text:
                return AgenticResult(
                    user_input="",
                    transcribed_text="",
                    generated_command="",
                    execution_result=ExecutionResult(
                        return_code=-1,
                        stdout="",
                        stderr="No speech detected",
                        execution_time=0,
                        success=False
                    ),
                    confidence=0.0,
                    success=False,
                    error_message="No speech detected"
                )
            
            # Step 2: Generate command
            logger.info(f"Generating command for: {transcribed_text}")
            command_result = self.command_generator.generate_command(
                transcribed_text, 
                context=self.current_context
            )
            
            # Step 3: Safety check
            if not self._is_command_safe(command_result):
                return AgenticResult(
                    user_input=transcribed_text,
                    transcribed_text=transcribed_text,
                    generated_command=command_result.command,
                    execution_result=ExecutionResult(
                        return_code=-1,
                        stdout="",
                        stderr="Command blocked for safety reasons",
                        execution_time=0,
                        success=False
                    ),
                    confidence=confidence,
                    success=False,
                    error_message="Command blocked for safety reasons"
                )
            
            # Step 4: Execute command
            logger.info(f"Executing command: {command_result.command}")
            execution_result = self.executor.execute_safe(
                command_result.command,
                require_confirmation=self.safety_config.require_confirmation
            )
            
            # Step 5: Create result
            result = AgenticResult(
                user_input=transcribed_text,
                transcribed_text=transcribed_text,
                generated_command=command_result.command,
                execution_result=execution_result,
                confidence=confidence,
                success=execution_result.success
            )
            
            # Step 6: Update session
            self._update_session(result)
            
            logger.info(f"Operation completed successfully: {result.success}")
            return result
            
        except Exception as e:
            logger.error(f"Error in listen_and_execute: {e}")
            return AgenticResult(
                user_input="",
                transcribed_text="",
                generated_command="",
                execution_result=ExecutionResult(
                    return_code=-1,
                    stdout="",
                    stderr=str(e),
                    execution_time=0,
                    success=False
                ),
                confidence=0.0,
                success=False,
                error_message=str(e)
            )
    
    def process_text_input(self, text_input: str) -> AgenticResult:
        """
        Process text input and execute the corresponding command.
        
        Args:
            text_input: Natural language text input
            
        Returns:
            AgenticResult with complete operation details
        """
        try:
            # Step 1: Generate command
            logger.info(f"Generating command for: {text_input}")
            command_result = self.command_generator.generate_command(
                text_input, 
                context=self.current_context
            )
            
            # Step 2: Safety check
            if not self._is_command_safe(command_result):
                return AgenticResult(
                    user_input=text_input,
                    transcribed_text=text_input,
                    generated_command=command_result.command,
                    execution_result=ExecutionResult(
                        return_code=-1,
                        stdout="",
                        stderr="Command blocked for safety reasons",
                        execution_time=0,
                        success=False
                    ),
                    confidence=1.0,
                    success=False,
                    error_message="Command blocked for safety reasons"
                )
            
            # Step 3: Execute command
            logger.info(f"Executing command: {command_result.command}")
            execution_result = self.executor.execute_safe(
                command_result.command,
                require_confirmation=self.safety_config.require_confirmation
            )
            
            # Step 4: Create result
            result = AgenticResult(
                user_input=text_input,
                transcribed_text=text_input,
                generated_command=command_result.command,
                execution_result=execution_result,
                confidence=1.0,
                success=execution_result.success
            )
            
            # Step 5: Update session
            self._update_session(result)
            
            logger.info(f"Operation completed successfully: {result.success}")
            return result
            
        except Exception as e:
            logger.error(f"Error in process_text_input: {e}")
            return AgenticResult(
                user_input=text_input,
                transcribed_text=text_input,
                generated_command="",
                execution_result=ExecutionResult(
                    return_code=-1,
                    stdout="",
                    stderr=str(e),
                    execution_time=0,
                    success=False
                ),
                confidence=1.0,
                success=False,
                error_message=str(e)
            )
    
    def _is_command_safe(self, command_result: CommandResult) -> bool:
        """
        Check if the generated command is safe to execute.
        
        Args:
            command_result: Generated command result
            
        Returns:
            True if command is safe
        """
        # Check risk score
        if command_result.risk_score > self.safety_config.max_risk_score:
            logger.warning(f"Command blocked due to high risk score: {command_result.risk_score}")
            return False
        
        # Check if command requires admin privileges
        if command_result.requires_admin and not os_detector.is_admin():
            logger.warning("Command blocked: requires administrative privileges")
            return False
        
        # Check whitelist mode
        if self.safety_config.whitelist_mode:
            if command_result.command not in self.safety_config.whitelisted_commands:
                logger.warning(f"Command blocked: not in whitelist: {command_result.command}")
                return False
        
        # Check blocked commands
        for blocked_cmd in self.safety_config.blocked_commands:
            if blocked_cmd.lower() in command_result.command.lower():
                logger.warning(f"Command blocked: matches blocked pattern: {blocked_cmd}")
                return False
        
        return True
    
    def _update_session(self, result: AgenticResult) -> None:
        """
        Update session state with operation result.
        
        Args:
            result: Operation result
        """
        # Add to history
        self.session_history.append({
            'timestamp': time.time(),
            'user_input': result.user_input,
            'command': result.generated_command,
            'success': result.success,
            'execution_time': result.execution_result.execution_time
        })
        
        # Keep history size manageable
        if len(self.session_history) > 100:
            self.session_history = self.session_history[-50:]
        
        # Update context
        if result.success:
            self.current_context['last_successful_command'] = result.generated_command
            self.current_context['last_successful_output'] = result.execution_result.stdout
        else:
            self.current_context['last_error'] = result.execution_result.stderr
    
    def get_session_summary(self) -> Dict[str, Any]:
        """
        Get summary of current session.
        
        Returns:
            Dictionary with session information
        """
        total_operations = len(self.session_history)
        successful_operations = sum(1 for op in self.session_history if op['success'])
        
        return {
            'total_operations': total_operations,
            'successful_operations': successful_operations,
            'success_rate': successful_operations / total_operations if total_operations > 0 else 0,
            'current_context': self.current_context,
            'system_info': os_detector.get_system_info(),
            'configuration': self.config.get_config_summary()
        }
    
    def clear_session(self) -> None:
        """Clear session history and context."""
        self.session_history.clear()
        self.current_context.clear()
        logger.info("Session cleared")
    
    def get_available_commands(self) -> List[str]:
        """
        Get list of available commands for the current system.
        
        Returns:
            List of available command examples
        """
        os_commands = os_detector.get_os_specific_commands()
        
        examples = [
            "Show me all files in the current directory",
            "List running processes",
            "Check disk space",
            "Show network connections",
            "Find files modified in the last 24 hours",
            "Display system information",
            "Show environment variables",
            "List installed packages",
            "Check system resources",
            "Show user information"
        ]
        
        return examples
    
    def switch_stt_engine(self, engine: str) -> bool:
        """
        Switch to a different STT engine.
        
        Args:
            engine: New STT engine to use
            
        Returns:
            True if switch was successful
        """
        try:
            self.speech_handler.switch_engine(engine)
            logger.info(f"Switched to STT engine: {engine}")
            return True
        except Exception as e:
            logger.error(f"Error switching STT engine: {e}")
            return False
    
    def switch_llm_provider(self, provider: str) -> bool:
        """
        Switch to a different LLM provider.
        
        Args:
            provider: New LLM provider to use
            
        Returns:
            True if switch was successful
        """
        try:
            self.command_generator.switch_provider(provider)
            logger.info(f"Switched to LLM provider: {provider}")
            return True
        except Exception as e:
            logger.error(f"Error switching LLM provider: {e}")
            return False
    
    def get_system_status(self) -> Dict[str, Any]:
        """
        Get comprehensive system status.
        
        Returns:
            Dictionary with system status information
        """
        return {
            'os_info': os_detector.get_os_info(),
            'system_resources': os_detector.get_system_resources(),
            'network_interfaces': os_detector.get_network_interfaces(),
            'available_shells': [shell.value for shell in os_detector.get_available_shells()],
            'stt_engines': self.speech_handler.get_available_engines(),
            'llm_providers': self.command_generator.get_available_providers(),
            'audio_devices': self.speech_handler.get_audio_devices(),
            'executor_info': self.executor.get_system_info()
        }
    
    def cleanup(self) -> None:
        """Clean up resources."""
        try:
            self.speech_handler.cleanup()
            logger.info("Agentic Helper cleaned up successfully")
        except Exception as e:
            logger.error(f"Error during cleanup: {e}")
