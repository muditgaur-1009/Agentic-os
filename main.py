#!/usr/bin/env python3
"""
Agentic OS Helper - Main Application Entry Point

This is the main entry point for the Agentic OS Helper application.
It provides both GUI and CLI interfaces for interacting with the system.
"""

import argparse
import sys
import os
from pathlib import Path

# Add the project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from agentic_os import AgenticHelper
from agentic_os.cli import main as cli_main
from agentic_os.gui import main as gui_main
from agentic_os.utils.logger import setup_logger
from agentic_os.utils.config import get_config


def main():
    """Main entry point for the application."""
    parser = argparse.ArgumentParser(
        description="Agentic OS Helper - AI-powered OS command generation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                    # Start GUI mode
  %(prog)s --cli              # Start CLI mode
  %(prog)s --cli "list files" # Execute single command
  %(prog)s --cli --voice      # Start voice listening
  %(prog)s --cli --interactive # Start interactive CLI
        """
    )
    
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Use command-line interface instead of GUI"
    )
    
    parser.add_argument(
        "--config",
        type=str,
        help="Path to configuration file"
    )
    
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Set logging level"
    )
    
    # Pass through arguments to CLI
    parser.add_argument(
        "cli_args",
        nargs="*",
        help="Arguments to pass to CLI mode"
    )
    
    args = parser.parse_args()
    
    try:
        # Setup logging
        setup_logger(level=args.log_level)
        
        # Load configuration
        if args.config:
            # TODO: Load custom config file
            pass
        
        # Start appropriate interface
        if args.cli:
            # CLI mode
            if args.cli_args:
                # Pass arguments to CLI
                sys.argv = [sys.argv[0]] + args.cli_args
            cli_main()
        else:
            # GUI mode (default)
            gui_main()
            
    except KeyboardInterrupt:
        print("\nApplication interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
