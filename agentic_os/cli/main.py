"""
CLI Main Module

This module provides the command-line interface for the Agentic Network Helper,
allowing users to interact with the system via text commands and voice input.
"""

import argparse
import sys
import signal
import time
from typing import Optional, Dict, Any
from pathlib import Path

from loguru import logger

from ..core import AgenticHelper, AgenticResult
from ..utils.config import get_config
from ..utils.logger import get_structured_logger
from ..utils.os_detector import os_detector


class CLI:
    """
    Command-line interface for the Agentic Network Helper.
    
    Provides an interactive shell-like interface for executing
    natural language commands and managing the system.
    """
    
    def __init__(self):
        """Initialize the CLI."""
        self.config = get_config()
        self.logger = get_structured_logger()
        self.agentic_helper = None
        self.running = False
        
        # Setup signal handlers
        signal.signal(signal.SIGINT, self.signal_handler)
        signal.signal(signal.SIGTERM, self.signal_handler)
        
        logger.info("CLI initialized")
    
    def init_agentic_helper(self) -> bool:
        """Initialize the Agentic Helper."""
        try:
            self.agentic_helper = AgenticHelper()
            logger.info("Agentic Helper initialized successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to initialize Agentic Helper: {e}")
            print(f"Error: Failed to initialize Agentic Helper: {e}")
            return False
    
    def signal_handler(self, signum, frame):
        """Handle system signals."""
        print("\nShutting down...")
        self.cleanup()
        sys.exit(0)
    
    def cleanup(self):
        """Clean up resources."""
        try:
            if self.agentic_helper:
                self.agentic_helper.cleanup()
            logger.info("CLI cleaned up successfully")
        except Exception as e:
            logger.error(f"Error during cleanup: {e}")
    
    def print_banner(self):
        """Print the application banner."""
        banner = """
╔══════════════════════════════════════════════════════════════╗
║                    Agentic OS Helper v1.0.0                  ║
║                                                              ║
║  AI-powered OS command generation from natural language     ║
║  Type 'help' for available commands, 'quit' to exit         ║
╚══════════════════════════════════════════════════════════════╝
        """
        print(banner)
    
    def print_help(self):
        """Print help information."""
        help_text = """
Available Commands:
  <text>              Execute a natural language command
  voice               Start voice listening mode
  status              Show system status
  config              Show current configuration
  session             Show session summary
  clear               Clear session history
  help                Show this help message
  quit/exit           Exit the application

Examples:
  "list all files in current directory"
  "show running processes"
  "check disk space"
  "display system information"
  voice

Keyboard Shortcuts:
  Ctrl+C              Exit the application
  Ctrl+D              Exit the application (Unix)
        """
        print(help_text)
    
    def execute_command(self, text: str) -> None:
        """Execute a text command."""
        if not self.agentic_helper:
            print("Error: Agentic Helper not initialized")
            return
        
        try:
            print(f"Executing: {text}")
            result = self.agentic_helper.process_text_input(text)
            
            if result.success:
                print("✅ Command executed successfully")
                if result.execution_result.stdout:
                    print("Output:")
                    print(result.execution_result.stdout)
            else:
                print(f"❌ Command failed: {result.error_message}")
                if result.execution_result.stderr:
                    print("Error output:")
                    print(result.execution_result.stderr)
            
        except Exception as e:
            logger.error(f"Error executing command: {e}")
            print(f"Error: {str(e)}")
    
    def start_voice_listening(self) -> None:
        """Start voice listening mode."""
        if not self.agentic_helper:
            print("Error: Agentic Helper not initialized")
            return
        
        try:
            print("🎤 Listening for voice input... (speak now)")
            result = self.agentic_helper.listen_and_execute()
            
            if result.success:
                print(f"✅ Voice command executed: {result.generated_command}")
                if result.execution_result.stdout:
                    print("Output:")
                    print(result.execution_result.stdout)
            else:
                print(f"❌ Voice command failed: {result.error_message}")
                
        except Exception as e:
            logger.error(f"Error in voice listening: {e}")
            print(f"Error: {str(e)}")
    
    def show_status(self) -> None:
        """Show system status."""
        if not self.agentic_helper:
            print("Error: Agentic Helper not initialized")
            return
        
        try:
            status = self.agentic_helper.get_system_status()
            
            print("\n=== System Status ===")
            
            # OS Information
            if "os_info" in status:
                os_info = status["os_info"]
                print(f"OS: {os_info.get('os_name', 'Unknown')} {os_info.get('os_version', '')}")
                print(f"Shell: {os_info.get('shell_type', 'Unknown')}")
                print(f"Admin: {'Yes' if os_info.get('is_admin', False) else 'No'}")
            
            # System Resources
            if "system_resources" in status:
                resources = status["system_resources"]
                print(f"CPU: {resources.get('cpu_percent', 0):.1f}%")
                print(f"Memory: {resources.get('memory_percent', 0):.1f}%")
                print(f"Disk: {resources.get('disk_percent', 0):.1f}%")
            
            # Available Components
            print(f"STT Engines: {', '.join(status.get('stt_engines', []))}")
            print(f"LLM Providers: {', '.join(status.get('llm_providers', []))}")
            
            print("===================\n")
            
        except Exception as e:
            logger.error(f"Error showing status: {e}")
            print(f"Error: {str(e)}")
    
    def show_config(self) -> None:
        """Show current configuration."""
        try:
            config_summary = self.config.get_config_summary()
            
            print("\n=== Configuration ===")
            import json
            print(json.dumps(config_summary, indent=2))
            print("=====================\n")
            
        except Exception as e:
            logger.error(f"Error showing config: {e}")
            print(f"Error: {str(e)}")
    
    def show_session(self) -> None:
        """Show session summary."""
        if not self.agentic_helper:
            print("Error: Agentic Helper not initialized")
            return
        
        try:
            summary = self.agentic_helper.get_session_summary()
            
            print("\n=== Session Summary ===")
            print(f"Total Operations: {summary.get('total_operations', 0)}")
            print(f"Successful Operations: {summary.get('successful_operations', 0)}")
            print(f"Success Rate: {summary.get('success_rate', 0):.1%}")
            print("=======================\n")
            
        except Exception as e:
            logger.error(f"Error showing session: {e}")
            print(f"Error: {str(e)}")
    
    def clear_session(self) -> None:
        """Clear session history."""
        if not self.agentic_helper:
            print("Error: Agentic Helper not initialized")
            return
        
        try:
            self.agentic_helper.clear_session()
            print("Session cleared")
        except Exception as e:
            logger.error(f"Error clearing session: {e}")
            print(f"Error: {str(e)}")
    
    def interactive_mode(self) -> None:
        """Start interactive mode."""
        if not self.init_agentic_helper():
            return
        
        self.running = True
        self.print_banner()
        
        while self.running:
            try:
                # Get user input
                prompt = "agentic> "
                user_input = input(prompt).strip()
                
                if not user_input:
                    continue
                
                # Process commands
                if user_input.lower() in ['quit', 'exit', 'q']:
                    break
                elif user_input.lower() == 'help':
                    self.print_help()
                elif user_input.lower() == 'voice':
                    self.start_voice_listening()
                elif user_input.lower() == 'status':
                    self.show_status()
                elif user_input.lower() == 'config':
                    self.show_config()
                elif user_input.lower() == 'session':
                    self.show_session()
                elif user_input.lower() == 'clear':
                    self.clear_session()
                else:
                    # Execute as natural language command
                    self.execute_command(user_input)
                
            except KeyboardInterrupt:
                print("\nUse 'quit' to exit or 'help' for commands")
            except EOFError:
                break
            except Exception as e:
                logger.error(f"Error in interactive mode: {e}")
                print(f"Error: {str(e)}")
        
        self.cleanup()
    
    def execute_single_command(self, command: str) -> None:
        """Execute a single command and exit."""
        if not self.init_agentic_helper():
            sys.exit(1)
        
        try:
            self.execute_command(command)
        finally:
            self.cleanup()


def main():
    """Main entry point for CLI application."""
    parser = argparse.ArgumentParser(
        description="Agentic OS Helper - AI-powered OS command generation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s "list all files in current directory"
  %(prog)s "show running processes"
  %(prog)s --interactive
  %(prog)s --voice
        """
    )
    
    parser.add_argument(
        "command",
        nargs="?",
        help="Natural language command to execute"
    )
    
    parser.add_argument(
        "-i", "--interactive",
        action="store_true",
        help="Start interactive mode"
    )
    
    parser.add_argument(
        "-v", "--voice",
        action="store_true",
        help="Start voice listening mode"
    )
    
    parser.add_argument(
        "-s", "--status",
        action="store_true",
        help="Show system status"
    )
    
    parser.add_argument(
        "-c", "--config",
        action="store_true",
        help="Show configuration"
    )
    
    parser.add_argument(
        "--session",
        action="store_true",
        help="Show session summary"
    )
    
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Clear session history"
    )
    
    args = parser.parse_args()
    
    try:
        cli = CLI()
        
        if args.interactive:
            cli.interactive_mode()
        elif args.voice:
            if cli.init_agentic_helper():
                cli.start_voice_listening()
        elif args.status:
            if cli.init_agentic_helper():
                cli.show_status()
        elif args.config:
            cli.show_config()
        elif args.session:
            if cli.init_agentic_helper():
                cli.show_session()
        elif args.clear:
            if cli.init_agentic_helper():
                cli.clear_session()
        elif args.command:
            cli.execute_single_command(args.command)
        else:
            # No arguments provided, start interactive mode
            cli.interactive_mode()
            
    except Exception as e:
        logger.error(f"CLI error: {e}")
        print(f"Error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
