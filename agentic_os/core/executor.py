"""
Command Executor Module

This module provides safe command execution with proper error handling,
output capture, and timeout management.
"""

import os
import sys
import time
import signal
import subprocess
import threading
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path
from dataclasses import dataclass
from loguru import logger

from ..utils.config import get_system_config
from ..utils.logger import get_structured_logger
from ..utils.os_detector import os_detector


@dataclass
class ExecutionResult:
    """Result of command execution."""
    return_code: int
    stdout: str
    stderr: str
    execution_time: float
    success: bool
    error_message: Optional[str] = None
    killed_by_timeout: bool = False


class CommandExecutor:
    """
    Safe command executor with timeout, error handling, and output capture.
    
    Provides methods to execute OS commands safely with proper
    resource management and error handling.
    """
    
    def __init__(self, working_directory: str = None, timeout: int = None):
        """
        Initialize the command executor.
        
        Args:
            working_directory: Default working directory for commands
            timeout: Default timeout for command execution in seconds
        """
        self.config = get_system_config()
        self.logger = get_structured_logger()
        
        self.working_directory = working_directory or self.config.working_directory
        self.timeout = timeout or self.config.max_execution_time
        self.current_process = None
        
        # Ensure working directory exists
        Path(self.working_directory).mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Command executor initialized with working directory: {self.working_directory}")
    
    def execute(self, command: str, timeout: Optional[int] = None, 
                shell_type: Optional[str] = None) -> ExecutionResult:
        """
        Execute a command safely.
        
        Args:
            command: Command to execute
            timeout: Execution timeout in seconds
            shell_type: Shell type to use (auto, powershell, bash, cmd)
            
        Returns:
            ExecutionResult with command output and metadata
        """
        start_time = time.time()
        
        try:
            # Validate command
            if not command or not command.strip():
                raise ValueError("Command cannot be empty")
            
            # Determine shell type
            shell_type = shell_type or self.config.default_shell
            if shell_type == "auto":
                shell_type = os_detector.get_shell_type().value
            
            # Build command
            cmd_list = self._build_command(command, shell_type)
            
            # Execute command
            result = self._run_command(cmd_list, timeout or self.timeout)
            
            # Calculate execution time
            execution_time = time.time() - start_time
            
            # Log execution
            self.logger.log_command_execution(
                command=command,
                result={
                    "return_code": result.return_code,
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                    "execution_time": execution_time,
                    "success": result.success
                },
                user_input=command,
                execution_time=execution_time
            )
            
            logger.info(f"Command executed successfully in {execution_time:.2f}s")
            return result
            
        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(f"Error executing command: {e}")
            
            return ExecutionResult(
                return_code=-1,
                stdout="",
                stderr=str(e),
                execution_time=execution_time,
                success=False,
                error_message=str(e)
            )
    
    def _build_command(self, command: str, shell_type: str) -> List[str]:
        """Build command list for subprocess execution."""
        if shell_type == "powershell":
            return ["powershell", "-Command", command]
        elif shell_type == "cmd":
            return ["cmd", "/c", command]
        elif shell_type == "bash":
            return ["bash", "-c", command]
        elif shell_type == "zsh":
            return ["zsh", "-c", command]
        else:
            # Default to system shell
            return os_detector.get_command_prefix() + [command]
    
    def _run_command(self, cmd_list: List[str], timeout: int) -> ExecutionResult:
        """Run command with timeout and output capture."""
        process = None
        stdout_data = []
        stderr_data = []
        
        try:
            # Start process
            process = subprocess.Popen(
                cmd_list,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=self.working_directory,
                env=self._get_environment(),
                preexec_fn=self._setup_process if os.name != 'nt' else None
            )
            
            self.current_process = process
            
            # Read output with timeout
            stdout_thread = threading.Thread(target=self._read_output, args=(process.stdout, stdout_data))
            stderr_thread = threading.Thread(target=self._read_output, args=(process.stderr, stderr_data))
            
            stdout_thread.daemon = True
            stderr_thread.daemon = True
            
            stdout_thread.start()
            stderr_thread.start()
            
            # Wait for completion with timeout
            try:
                return_code = process.wait(timeout=timeout)
                killed_by_timeout = False
            except subprocess.TimeoutExpired:
                # Kill process on timeout
                self._kill_process(process)
                return_code = -1
                killed_by_timeout = True
            
            # Wait for output threads
            stdout_thread.join(timeout=1)
            stderr_thread.join(timeout=1)
            
            # Get output
            stdout = ''.join(stdout_data)
            stderr = ''.join(stderr_data)
            
            return ExecutionResult(
                return_code=return_code,
                stdout=stdout,
                stderr=stderr,
                execution_time=0,  # Will be set by caller
                success=return_code == 0,
                killed_by_timeout=killed_by_timeout
            )
            
        except Exception as e:
            if process:
                self._kill_process(process)
            
            return ExecutionResult(
                return_code=-1,
                stdout='',
                stderr=str(e),
                execution_time=0,
                success=False,
                error_message=str(e)
            )
        finally:
            self.current_process = None
    
    def _read_output(self, pipe, output_list):
        """Read output from pipe and append to list."""
        try:
            for line in iter(pipe.readline, ''):
                output_list.append(line)
        except Exception:
            pass
    
    def _setup_process(self):
        """Setup process for Unix systems."""
        # Set process group to allow killing child processes
        os.setpgrp()
    
    def _kill_process(self, process):
        """Kill process and its children."""
        try:
            if os.name == 'nt':
                # Windows
                process.terminate()
                process.wait(timeout=5)
                if process.poll() is None:
                    process.kill()
            else:
                # Unix
                os.killpg(os.getpgid(process.pid), signal.SIGTERM)
                process.wait(timeout=5)
                if process.poll() is None:
                    os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except Exception as e:
            logger.warning(f"Error killing process: {e}")
    
    def _get_environment(self) -> Dict[str, str]:
        """Get environment variables for command execution."""
        env = os.environ.copy()
        
        # Add custom environment variables
        env.update({
            'AGENTIC_OS': '1',
            'AGENTIC_WORKING_DIR': self.working_directory,
            'AGENTIC_TIMESTAMP': str(int(time.time()))
        })
        
        return env
    
    def execute_safe(self, command: str, require_confirmation: bool = True) -> ExecutionResult:
        """
        Execute command with additional safety checks.
        
        Args:
            command: Command to execute
            require_confirmation: Whether to require user confirmation for risky commands
            
        Returns:
            ExecutionResult with command output and metadata
        """
        # Validate command safety
        is_safe, reason = os_detector.validate_command(command)
        
        if not is_safe:
            logger.warning(f"Command blocked for safety: {reason}")
            return ExecutionResult(
                return_code=-1,
                stdout="",
                stderr=f"Command blocked for safety: {reason}",
                execution_time=0,
                success=False,
                error_message=reason
            )
        
        # Check if confirmation is required
        if require_confirmation and self._requires_confirmation(command):
            # In a real implementation, this would prompt the user
            logger.info("Command requires confirmation (skipping in automated mode)")
            return ExecutionResult(
                return_code=-1,
                stdout="",
                stderr="Command requires user confirmation",
                execution_time=0,
                success=False,
                error_message="User confirmation required"
            )
        
        return self.execute(command)
    
    def _requires_confirmation(self, command: str) -> bool:
        """Check if command requires user confirmation."""
        risky_patterns = [
            r'rm\s+',
            r'del\s+',
            r'delete\s+',
            r'kill\s+',
            r'taskkill\s+',
            r'shutdown\s+',
            r'restart\s+',
            r'reboot\s+',
            r'format\s+',
            r'mkfs\s+',
            r'fdisk\s+',
            r'parted\s+',
            r'chmod\s+777',
            r'chown\s+root',
            r'net\s+user',
            r'net\s+localgroup'
        ]
        
        import re
        for pattern in risky_patterns:
            if re.search(pattern, command, re.IGNORECASE):
                return True
        
        return False
    
    def execute_batch(self, commands: List[str], stop_on_error: bool = True) -> List[ExecutionResult]:
        """
        Execute multiple commands in sequence.
        
        Args:
            commands: List of commands to execute
            stop_on_error: Whether to stop execution on first error
            
        Returns:
            List of ExecutionResult objects
        """
        results = []
        
        for i, command in enumerate(commands):
            logger.info(f"Executing command {i+1}/{len(commands)}: {command}")
            
            result = self.execute(command)
            results.append(result)
            
            if not result.success and stop_on_error:
                logger.error(f"Batch execution stopped due to error in command {i+1}")
                break
        
        return results
    
    def execute_with_input(self, command: str, input_data: str, 
                          timeout: Optional[int] = None) -> ExecutionResult:
        """
        Execute command with input data.
        
        Args:
            command: Command to execute
            input_data: Input data to provide to command
            timeout: Execution timeout in seconds
            
        Returns:
            ExecutionResult with command output and metadata
        """
        start_time = time.time()
        
        try:
            cmd_list = self._build_command(command, "auto")
            
            process = subprocess.Popen(
                cmd_list,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=self.working_directory,
                env=self._get_environment()
            )
            
            self.current_process = process
            
            # Provide input and get output
            stdout, stderr = process.communicate(input=input_data, timeout=timeout or self.timeout)
            
            execution_time = time.time() - start_time
            
            return ExecutionResult(
                return_code=process.returncode,
                stdout=stdout,
                stderr=stderr,
                execution_time=execution_time,
                success=process.returncode == 0
            )
            
        except subprocess.TimeoutExpired:
            self._kill_process(process)
            return ExecutionResult(
                return_code=-1,
                stdout="",
                stderr="Command timed out",
                execution_time=time.time() - start_time,
                success=False,
                killed_by_timeout=True
            )
        except Exception as e:
            return ExecutionResult(
                return_code=-1,
                stdout="",
                stderr=str(e),
                execution_time=time.time() - start_time,
                success=False,
                error_message=str(e)
            )
        finally:
            self.current_process = None
    
    def get_system_info(self) -> Dict[str, Any]:
        """Get system information for command execution."""
        return {
            "working_directory": self.working_directory,
            "timeout": self.timeout,
            "os_info": os_detector.get_system_info(),
            "available_shells": [shell.value for shell in os_detector.get_available_shells()],
            "environment_variables": list(os_detector.get_environment_variables().keys())
        }
    
    def change_working_directory(self, new_directory: str) -> bool:
        """
        Change the working directory for command execution.
        
        Args:
            new_directory: New working directory path
            
        Returns:
            True if directory changed successfully
        """
        try:
            new_path = Path(new_directory).resolve()
            if new_path.exists() and new_path.is_dir():
                self.working_directory = str(new_path)
                logger.info(f"Working directory changed to: {self.working_directory}")
                return True
            else:
                logger.error(f"Invalid directory: {new_directory}")
                return False
        except Exception as e:
            logger.error(f"Error changing working directory: {e}")
            return False
    
    def kill_current_process(self) -> bool:
        """
        Kill the currently running process.
        
        Returns:
            True if process was killed successfully
        """
        if self.current_process:
            try:
                self._kill_process(self.current_process)
                logger.info("Current process killed")
                return True
            except Exception as e:
                logger.error(f"Error killing current process: {e}")
                return False
        return False


# Convenience functions
def create_executor(working_directory: str = None, timeout: int = None) -> CommandExecutor:
    """Create a command executor instance."""
    return CommandExecutor(working_directory, timeout)


def execute_command(command: str, working_directory: str = None, 
                   timeout: int = None) -> ExecutionResult:
    """Execute a single command."""
    executor = CommandExecutor(working_directory, timeout)
    return executor.execute(command)


def execute_safe_command(command: str, working_directory: str = None, 
                        timeout: int = None) -> ExecutionResult:
    """Execute a command with safety checks."""
    executor = CommandExecutor(working_directory, timeout)
    return executor.execute_safe(command)
