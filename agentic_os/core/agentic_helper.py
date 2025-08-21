"""
Agentic Helper Module

This module provides the main AgenticHelper class that orchestrates
speech recognition, command generation, and execution capabilities.
"""

import time
import threading
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger

from .speech_handler import SpeechHandler
from .command_generator import CommandGenerator
from .executor import CommandExecutor, ExecutionResult
from ..utils.config import get_config, get_stt_config, get_llm_config, get_safety_config
from ..utils.logger import get_structured_logger
from ..utils.os_detector import os_detector


@dataclass
class AgenticResult:
    """Result of an agentic operation."""
    
    success: bool
    input_text: str = ""
    generated_command: str = ""
    execution_result: Optional[ExecutionResult] = None
    error_message: str = ""
    confidence_score: float = 0.0
    processing_time: float = 0.0
    safety_checks_passed: bool = True
    user_confirmed: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


class AgenticHelper:
    """
    Main Agentic Helper class that orchestrates the entire system.
    
    This class integrates speech recognition, command generation,
    safety validation, and command execution into a unified interface.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize the Agentic Helper."""
        self.start_time = time.time()
        self.config = get_config()
        self.logger = get_structured_logger()
        
        # Initialize components
        self.speech_handler = SpeechHandler()
        self.command_generator = CommandGenerator()
        self.command_executor = CommandExecutor()
        
        # Session management
        self.session_history: List[Dict[str, Any]] = []
        self.context: Dict[str, Any] = {}
        
        # Threading
        self._lock = threading.Lock()
        self._running = True
        
        self.logger.info("AgenticHelper initialized successfully")
    
    def listen_and_execute(self) -> AgenticResult:
        """
        Listen for voice input and execute the resulting command.
        
        Returns:
            AgenticResult: The result of the operation
        """
        start_time = time.time()
        
        try:
            # Step 1: Speech to Text
            self.logger.info("Starting voice recognition...")
            transcribed_text = self.speech_handler.transcribe_audio()
            
            if not transcribed_text:
                return AgenticResult(
                    success=False,
                    error_message="No speech detected or transcription failed",
                    processing_time=time.time() - start_time
                )
            
            self.logger.info(f"Transcribed text: {transcribed_text}")
            
            # Step 2: Process the text input
            return self.process_text_input(transcribed_text)
            
        except Exception as e:
            self.logger.error(f"Error in listen_and_execute: {e}")
            return AgenticResult(
                success=False,
                error_message=str(e),
                processing_time=time.time() - start_time
            )
    
    def process_text_input(self, text: str) -> AgenticResult:
        """
        Process text input and execute the resulting command.
        
        Args:
            text: The natural language command text
            
        Returns:
            AgenticResult: The result of the operation
        """
        start_time = time.time()
        
        try:
            # Step 1: Generate command from text
            self.logger.info(f"Generating command for: {text}")
            command_result = self.command_generator.generate_command(text, self.context)
            
            if not command_result.success:
                return AgenticResult(
                    success=False,
                    input_text=text,
                    error_message=command_result.error_message,
                    processing_time=time.time() - start_time
                )
            
            generated_command = command_result.command
            confidence_score = command_result.confidence_score
            
            self.logger.info(f"Generated command: {generated_command} (confidence: {confidence_score:.2f})")
            
            # Step 2: Safety validation
            safety_result = self._is_command_safe(generated_command, confidence_score)
            if not safety_result["safe"]:
                return AgenticResult(
                    success=False,
                    input_text=text,
                    generated_command=generated_command,
                    error_message=safety_result["reason"],
                    confidence_score=confidence_score,
                    processing_time=time.time() - start_time,
                    safety_checks_passed=False
                )
            
            # Step 3: User confirmation (if required)
            if safety_result["requires_confirmation"]:
                user_confirmed = self._request_user_confirmation(generated_command, safety_result["reason"])
                if not user_confirmed:
                    return AgenticResult(
                        success=False,
                        input_text=text,
                        generated_command=generated_command,
                        error_message="User cancelled the operation",
                        confidence_score=confidence_score,
                        processing_time=time.time() - start_time,
                        safety_checks_passed=True,
                        user_confirmed=False
                    )
            
            # Step 4: Execute command
            self.logger.info(f"Executing command: {generated_command}")
            execution_result = self.command_executor.execute_safe(generated_command)
            
            # Step 5: Update session history
            self._update_session_history(text, generated_command, execution_result, confidence_score)
            
            # Step 6: Update context
            self._update_context(text, generated_command, execution_result)
            
            processing_time = time.time() - start_time
            
            return AgenticResult(
                success=execution_result.success,
                input_text=text,
                generated_command=generated_command,
                execution_result=execution_result,
                confidence_score=confidence_score,
                processing_time=processing_time,
                safety_checks_passed=True,
                user_confirmed=safety_result.get("requires_confirmation", False),
                metadata={
                    "command_type": command_result.command_type,
                    "risk_level": safety_result.get("risk_level", "low")
                }
            )
            
        except Exception as e:
            self.logger.error(f"Error in process_text_input: {e}")
            return AgenticResult(
                success=False,
                input_text=text,
                error_message=str(e),
                processing_time=time.time() - start_time
            )
    
    def _is_command_safe(self, command: str, confidence_score: float) -> Dict[str, Any]:
        """
        Check if a command is safe to execute.
        
        Args:
            command: The command to check
            confidence_score: The confidence score of the command generation
            
        Returns:
            Dict containing safety information
        """
        safety_config = get_safety_config()
        
        # Check confidence threshold
        if confidence_score < safety_config.min_confidence_threshold:
            return {
                "safe": False,
                "reason": f"Confidence score ({confidence_score:.2f}) below threshold ({safety_config.min_confidence_threshold})",
                "requires_confirmation": False,
                "risk_level": "high"
            }
        
        # Check for dangerous patterns
        is_safe, reason = os_detector.validate_command(command)
        if not is_safe:
            return {
                "safe": False,
                "reason": f"Command contains dangerous patterns: {reason}",
                "requires_confirmation": False,
                "risk_level": "high"
            }
        
        # Check whitelist/blacklist
        if safety_config.command_whitelist and command not in safety_config.command_whitelist:
            return {
                "safe": False,
                "reason": "Command not in whitelist",
                "requires_confirmation": False,
                "risk_level": "high"
            }
        
        if safety_config.command_blacklist and command in safety_config.command_blacklist:
            return {
                "safe": False,
                "reason": "Command in blacklist",
                "requires_confirmation": False,
                "risk_level": "high"
            }
        
        # Check if admin privileges are required
        requires_admin = self._command_requires_admin(command)
        if requires_admin and not os_detector.is_admin():
            return {
                "safe": False,
                "reason": "Command requires admin privileges",
                "requires_confirmation": False,
                "risk_level": "high"
            }
        
        # Determine if confirmation is required
        requires_confirmation = (
            safety_config.require_confirmation or
            confidence_score < safety_config.confirmation_threshold or
            requires_admin or
            self._is_risky_command(command)
        )
        
        risk_level = "high" if requires_confirmation else "low"
        
        return {
            "safe": True,
            "reason": "Command passed all safety checks",
            "requires_confirmation": requires_confirmation,
            "risk_level": risk_level
        }
    
    def _command_requires_admin(self, command: str) -> bool:
        """Check if a command requires admin privileges."""
        admin_patterns = [
            "sudo", "runas", "administrator", "elevate",
            "install", "uninstall", "system", "registry",
            "service", "task", "schedule", "firewall"
        ]
        
        command_lower = command.lower()
        return any(pattern in command_lower for pattern in admin_patterns)
    
    def _is_risky_command(self, command: str) -> bool:
        """Check if a command is considered risky."""
        risky_patterns = [
            "rm -rf", "del /s", "format", "dd if=",
            "shutdown", "reboot", "restart", "kill",
            "taskkill", "wmic", "reg delete"
        ]
        
        command_lower = command.lower()
        return any(pattern in command_lower for pattern in risky_patterns)
    
    def _request_user_confirmation(self, command: str, reason: str) -> bool:
        """
        Request user confirmation for a command.
        
        Args:
            command: The command to confirm
            reason: The reason confirmation is required
            
        Returns:
            True if user confirms, False otherwise
        """
        print(f"\n⚠️  Confirmation required: {reason}")
        print(f"Command: {command}")
        response = input("Execute this command? (y/N): ").strip().lower()
        return response in ['y', 'yes']
    
    def _update_session_history(self, input_text: str, command: str, 
                              execution_result: ExecutionResult, confidence_score: float) -> None:
        """Update the session history."""
        with self._lock:
            self.session_history.append({
                "timestamp": time.time(),
                "input_text": input_text,
                "generated_command": command,
                "success": execution_result.success,
                "confidence_score": confidence_score,
                "execution_time": execution_result.execution_time,
                "return_code": execution_result.return_code
            })
            
            # Limit history size
            if len(self.session_history) > 100:
                self.session_history = self.session_history[-50:]
    
    def _update_context(self, input_text: str, command: str, execution_result: ExecutionResult) -> None:
        """Update the conversation context."""
        with self._lock:
            self.context["last_input"] = input_text
            self.context["last_command"] = command
            self.context["last_success"] = execution_result.success
            self.context["last_output"] = execution_result.stdout[:500] if execution_result.stdout else ""
            self.context["session_count"] = len(self.session_history)
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get comprehensive system status."""
        try:
            status = {
                "os_info": os_detector.get_system_info(),
                "system_resources": os_detector.get_system_resources(),
                "network_interfaces": os_detector.get_network_interfaces(),
                "stt_engines": self.speech_handler.get_available_engines(),
                "llm_providers": self.command_generator.get_available_providers(),
                "session_info": {
                    "total_operations": len(self.session_history),
                    "successful_operations": sum(1 for op in self.session_history if op["success"]),
                    "uptime": time.time() - self.start_time
                }
            }
            return status
        except Exception as e:
            self.logger.error(f"Error getting system status: {e}")
            return {"error": str(e)}
    
    def get_session_summary(self) -> Dict[str, Any]:
        """Get a summary of the current session."""
        with self._lock:
            if not self.session_history:
                return {
                    "total_operations": 0,
                    "successful_operations": 0,
                    "success_rate": 0.0,
                    "average_confidence": 0.0,
                    "average_execution_time": 0.0
                }
            
            total_ops = len(self.session_history)
            successful_ops = sum(1 for op in self.session_history if op["success"])
            success_rate = successful_ops / total_ops if total_ops > 0 else 0.0
            
            avg_confidence = sum(op["confidence_score"] for op in self.session_history) / total_ops
            avg_execution_time = sum(op["execution_time"] for op in self.session_history) / total_ops
            
            return {
                "total_operations": total_ops,
                "successful_operations": successful_ops,
                "success_rate": success_rate,
                "average_confidence": avg_confidence,
                "average_execution_time": avg_execution_time,
                "uptime": time.time() - self.start_time
            }
    
    def clear_session(self) -> None:
        """Clear the session history."""
        with self._lock:
            self.session_history.clear()
            self.context.clear()
        self.logger.info("Session history cleared")
    
    def switch_stt_engine(self, engine_name: str) -> bool:
        """Switch to a different STT engine."""
        try:
            self.speech_handler.switch_engine(engine_name)
            self.logger.info(f"Switched to STT engine: {engine_name}")
            return True
        except Exception as e:
            self.logger.error(f"Error switching STT engine: {e}")
            return False
    
    def switch_llm_provider(self, provider_name: str) -> bool:
        """Switch to a different LLM provider."""
        try:
            self.command_generator.switch_provider(provider_name)
            self.logger.info(f"Switched to LLM provider: {provider_name}")
            return True
        except Exception as e:
            self.logger.error(f"Error switching LLM provider: {e}")
            return False
    
    def get_available_commands(self) -> List[str]:
        """Get a list of available commands."""
        return os_detector.get_os_specific_commands()
    
    def cleanup(self) -> None:
        """Clean up resources."""
        self._running = False
        try:
            self.speech_handler.cleanup()
            self.command_generator.cleanup()
            self.command_executor.cleanup()
            self.logger.info("AgenticHelper cleanup completed")
        except Exception as e:
            self.logger.error(f"Error during cleanup: {e}")


# Convenience functions
def create_agentic_helper(config_path: Optional[str] = None) -> AgenticHelper:
    """Create a new AgenticHelper instance."""
    return AgenticHelper(config_path)


def quick_execute(text: str) -> AgenticResult:
    """Quickly execute a text command without creating a persistent helper."""
    helper = AgenticHelper()
    try:
        return helper.process_text_input(text)
    finally:
        helper.cleanup()


def quick_listen_and_execute() -> AgenticResult:
    """Quickly listen and execute a voice command without creating a persistent helper."""
    helper = AgenticHelper()
    try:
        return helper.listen_and_execute()
    finally:
        helper.cleanup()
