"""
Logging Configuration Module

This module provides comprehensive logging setup with file rotation,
structured logging, and different log levels for the Agentic Network Helper.
"""

import os
import sys
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime
from loguru import logger
import json


class StructuredLogger:
    """
    Structured logging wrapper for the Agentic Network Helper.
    
    Provides methods for logging different types of events with
    structured data and proper formatting.
    """
    
    def __init__(self, log_dir: str = "logs", max_file_size: str = "10 MB", 
                 retention: str = "30 days"):
        """
        Initialize the structured logger.
        
        Args:
            log_dir: Directory to store log files
            max_file_size: Maximum size of log files before rotation
            retention: How long to keep log files
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        
        # Remove default logger
        logger.remove()
        
        # Add console logger with colors
        logger.add(
            sys.stdout,
            format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
                   "<level>{level: <8}</level> | "
                   "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
                   "<level>{message}</level>",
            level="INFO",
            colorize=True
        )
        
        # Add file logger for all levels
        logger.add(
            self.log_dir / "agentic_os_{time:YYYY-MM-DD}.log",
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
            level="DEBUG",
            rotation=max_file_size,
            retention=retention,
            compression="zip",
            serialize=True
        )
        
        # Add error-only logger
        logger.add(
            self.log_dir / "errors_{time:YYYY-MM-DD}.log",
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
            level="ERROR",
            rotation=max_file_size,
            retention=retention,
            compression="zip",
            serialize=True
        )
        
        # Add command execution logger
        logger.add(
            self.log_dir / "commands_{time:YYYY-MM-DD}.log",
            format="{time:YYYY-MM-DD HH:mm:ss} | {message}",
            level="INFO",
            rotation=max_file_size,
            retention=retention,
            compression="zip",
            filter=lambda record: "command" in record["extra"]
        )
    
    def log_command_execution(self, command: str, result: Dict[str, Any], 
                            user_input: str, execution_time: float) -> None:
        """
        Log command execution with structured data.
        
        Args:
            command: The executed command
            result: Command execution result
            user_input: Original user input
            execution_time: Time taken to execute
        """
        log_data = {
            "timestamp": datetime.now().isoformat(),
            "user_input": user_input,
            "command": command,
            "return_code": result.get("return_code"),
            "stdout": result.get("stdout", "")[:1000],  # Truncate long output
            "stderr": result.get("stderr", "")[:1000],
            "execution_time": execution_time,
            "success": result.get("return_code") == 0
        }
        
        logger.bind(command=True).info(f"Command executed: {json.dumps(log_data)}")
    
    def log_speech_recognition(self, audio_file: str, recognized_text: str, 
                             confidence: float, engine: str) -> None:
        """
        Log speech recognition events.
        
        Args:
            audio_file: Path to audio file
            recognized_text: Recognized text
            confidence: Recognition confidence
            engine: STT engine used
        """
        log_data = {
            "timestamp": datetime.now().isoformat(),
            "audio_file": audio_file,
            "recognized_text": recognized_text,
            "confidence": confidence,
            "engine": engine
        }
        
        logger.info(f"Speech recognition: {json.dumps(log_data)}")
    
    def log_llm_interaction(self, prompt: str, response: str, model: str, 
                          tokens_used: int, response_time: float) -> None:
        """
        Log LLM interactions.
        
        Args:
            prompt: Input prompt
            response: LLM response
            model: Model used
            tokens_used: Number of tokens used
            response_time: Time taken for response
        """
        log_data = {
            "timestamp": datetime.now().isoformat(),
            "prompt": prompt[:500],  # Truncate long prompts
            "response": response[:1000],  # Truncate long responses
            "model": model,
            "tokens_used": tokens_used,
            "response_time": response_time
        }
        
        logger.info(f"LLM interaction: {json.dumps(log_data)}")
    
    def log_safety_check(self, command: str, is_safe: bool, reason: str, 
                        risk_score: float) -> None:
        """
        Log safety check results.
        
        Args:
            command: Command being checked
            is_safe: Whether command is safe
            reason: Reason for safety decision
            risk_score: Calculated risk score
        """
        log_data = {
            "timestamp": datetime.now().isoformat(),
            "command": command,
            "is_safe": is_safe,
            "reason": reason,
            "risk_score": risk_score
        }
        
        level = "WARNING" if not is_safe else "INFO"
        logger.log(level, f"Safety check: {json.dumps(log_data)}")
    
    def log_system_event(self, event_type: str, details: Dict[str, Any]) -> None:
        """
        Log system events.
        
        Args:
            event_type: Type of system event
            details: Event details
        """
        log_data = {
            "timestamp": datetime.now().isoformat(),
            "event_type": event_type,
            "details": details
        }
        
        logger.info(f"System event: {json.dumps(log_data)}")
    
    def log_error(self, error: Exception, context: Dict[str, Any] = None) -> None:
        """
        Log errors with context.
        
        Args:
            error: The exception that occurred
            context: Additional context information
        """
        log_data = {
            "timestamp": datetime.now().isoformat(),
            "error_type": type(error).__name__,
            "error_message": str(error),
            "context": context or {}
        }
        
        logger.error(f"Error occurred: {json.dumps(log_data)}")
    
    def log_performance(self, operation: str, duration: float, 
                       metadata: Dict[str, Any] = None) -> None:
        """
        Log performance metrics.
        
        Args:
            operation: Operation being measured
            duration: Duration in seconds
            metadata: Additional performance data
        """
        log_data = {
            "timestamp": datetime.now().isoformat(),
            "operation": operation,
            "duration": duration,
            "metadata": metadata or {}
        }
        
        logger.info(f"Performance: {json.dumps(log_data)}")
    
    def get_log_stats(self) -> Dict[str, Any]:
        """
        Get logging statistics.
        
        Returns:
            Dictionary with log statistics
        """
        stats = {
            "log_directory": str(self.log_dir),
            "log_files": [],
            "total_size": 0
        }
        
        try:
            for log_file in self.log_dir.glob("*.log"):
                size = log_file.stat().st_size
                stats["log_files"].append({
                    "name": log_file.name,
                    "size": size,
                    "modified": datetime.fromtimestamp(log_file.stat().st_mtime).isoformat()
                })
                stats["total_size"] += size
        except Exception as e:
            logger.error(f"Error getting log stats: {e}")
        
        return stats


def setup_logger(log_dir: str = "logs", level: str = "INFO", 
                max_file_size: str = "10 MB", retention: str = "30 days") -> StructuredLogger:
    """
    Set up the logging system.
    
    Args:
        log_dir: Directory to store log files
        level: Logging level
        max_file_size: Maximum size of log files before rotation
        retention: How long to keep log files
        
    Returns:
        Configured StructuredLogger instance
    """
    return StructuredLogger(log_dir, max_file_size, retention)


def get_logger() -> StructuredLogger:
    """
    Get the current logger instance.
    
    Returns:
        Current StructuredLogger instance
    """
    return logger


# Global logger instance
_structured_logger: Optional[StructuredLogger] = None


def get_structured_logger() -> StructuredLogger:
    """
    Get or create the global structured logger instance.
    
    Returns:
        Global StructuredLogger instance
    """
    global _structured_logger
    if _structured_logger is None:
        _structured_logger = setup_logger()
    return _structured_logger
