#!/usr/bin/env python3
"""
Setup script for Agentic OS Helper

This script installs the Agentic OS Helper package and its dependencies.
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read the README file
readme_path = Path(__file__).parent / "README.md"
long_description = ""
if readme_path.exists():
    with open(readme_path, "r", encoding="utf-8") as f:
        long_description = f.read()

# Read requirements
requirements_path = Path(__file__).parent / "requirements.txt"
requirements = []
if requirements_path.exists():
    with open(requirements_path, "r", encoding="utf-8") as f:
        requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="agentic-os",
    version="1.0.0",
    author="Agentic OS Team",
    author_email="team@agentic-os.com",
    description="AI-powered OS command generation from natural language",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/agentic-os/agentic-os",
    project_urls={
        "Bug Reports": "https://github.com/agentic-os/agentic-os/issues",
        "Source": "https://github.com/agentic-os/agentic-os",
        "Documentation": "https://github.com/agentic-os/agentic-os/blob/main/README.md",
    },
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: System Administrators",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: System :: Systems Administration",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.4.3",
            "pytest-mock>=3.12.0",
            "black>=23.11.0",
            "flake8>=6.1.0",
            "mypy>=1.7.1",
        ],
        "gui": [
            "customtkinter>=5.2.0",
            "tkinter-tooltip>=2.0.0",
        ],
        "voice": [
            "openai-whisper>=20231117",
            "speechrecognition>=3.10.0",
            "pyaudio>=0.2.11",
            "sounddevice>=0.4.6",
        ],
    },
    entry_points={
        "console_scripts": [
            "agentic-os=main:main",
            "agentic-cli=agentic_os.cli.main:main",
            "agentic-gui=agentic_os.gui.main_window:main",
        ],
    },
    include_package_data=True,
    package_data={
        "agentic_os": [
            "config/*.yaml",
            "config/*.yml",
        ],
    },
    keywords=[
        "ai",
        "artificial-intelligence",
        "natural-language",
        "command-line",
        "system-administration",
        "automation",
        "speech-recognition",
        "llm",
        "ollama",
        "openai",
    ],
    platforms=["Windows", "Linux", "macOS"],
    license="MIT",
    zip_safe=False,
)
