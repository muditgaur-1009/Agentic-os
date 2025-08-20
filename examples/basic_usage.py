#!/usr/bin/env python3
"""
Basic Usage Example

This script demonstrates basic usage of the Agentic OS Helper.
It shows how to use the system for simple command execution.
"""

import sys
from pathlib import Path

# Add the project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from agentic_os import AgenticHelper
from agentic_os.utils.logger import setup_logger


def main():
    """Demonstrate basic usage of Agentic OS Helper."""
    
    # Setup logging
    setup_logger(level="INFO")
    
    print("=== Agentic OS Helper - Basic Usage Example ===\n")
    
    try:
        # Initialize the Agentic Helper
        print("1. Initializing Agentic Helper...")
        helper = AgenticHelper()
        print("✅ Agentic Helper initialized successfully\n")
        
        # Show system status
        print("2. System Status:")
        status = helper.get_system_status()
        if "os_info" in status:
            os_info = status["os_info"]
            print(f"   OS: {os_info.get('os_name', 'Unknown')}")
            print(f"   Shell: {os_info.get('shell_type', 'Unknown')}")
            print(f"   Admin: {'Yes' if os_info.get('is_admin', False) else 'No'}")
        print()
        
        # Example commands to try
        example_commands = [
            "list all files in current directory",
            "show system information",
            "display current working directory",
            "show environment variables"
        ]
        
        print("3. Executing Example Commands:")
        for i, command in enumerate(example_commands, 1):
            print(f"\n   {i}. Executing: '{command}'")
            try:
                result = helper.process_text_input(command)
                
                if result.success:
                    print(f"   ✅ Success!")
                    if result.execution_result.stdout:
                        print(f"   Output: {result.execution_result.stdout.strip()}")
                else:
                    print(f"   ❌ Failed: {result.error_message}")
                    
            except Exception as e:
                print(f"   ❌ Error: {e}")
        
        # Show session summary
        print("\n4. Session Summary:")
        summary = helper.get_session_summary()
        print(f"   Total Operations: {summary.get('total_operations', 0)}")
        print(f"   Successful Operations: {summary.get('successful_operations', 0)}")
        print(f"   Success Rate: {summary.get('success_rate', 0):.1%}")
        
        # Cleanup
        print("\n5. Cleaning up...")
        helper.cleanup()
        print("✅ Cleanup completed")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1
    
    print("\n=== Example completed successfully! ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
