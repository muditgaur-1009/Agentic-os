"""
Agentic Network Helper - A sophisticated Python-based agentic system
that converts natural language commands to OS-level operations.
"""

__version__ = "1.0.0"
__author__ = "Agentic OS Team"
__description__ = "AI-powered OS command generation from natural language"

from .core import AgenticHelper
from .utils.os_detector import OSDetector
from .utils.logger import setup_logger

__all__ = [
    "AgenticHelper",
    "OSDetector", 
    "setup_logger"
]
