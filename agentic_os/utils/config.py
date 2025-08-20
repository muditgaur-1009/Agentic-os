"""
Configuration Management Module

This module handles configuration loading, validation, and management
for the Agentic Network Helper system.
"""

import os
import yaml
import json
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field
from dotenv import load_dotenv
from loguru import logger


@dataclass
class STTConfig:
    """Speech-to-Text configuration."""
    engine: str = "whisper"  # whisper, google, azure, etc.
    language: str = "en-US"
    timeout: int = 30
    sample_rate: int = 16000
    chunk_size: int = 1024
    whisper_model: str = "base"
    google_credentials: Optional[str] = None
    azure_key: Optional[str] = None
    azure_region: Optional[str] = None


@dataclass
class LLMConfig:
    """Language Model configuration."""
    provider: str = "ollama"  # ollama, openai, anthropic, etc.
    model: str = "llama2"
    temperature: float = 0.1
    max_tokens: int = 1000
    ollama_url: str = "http://localhost:11434"
    openai_api_key: Optional[str] = None
    openai_organization: Optional[str] = None
    anthropic_api_key: Optional[str] = None


@dataclass
class SafetyConfig:
    """Safety and validation configuration."""
    require_confirmation: bool = True
    max_risk_score: float = 0.7
    blocked_commands: List[str] = field(default_factory=lambda: [
        "rm -rf /", "del /s /q c:\\", "format", "dd if=/dev/zero",
        "mkfs", "fdisk", "parted", "shutdown", "halt", "reboot"
    ])
    admin_commands: List[str] = field(default_factory=lambda: [
        "net user", "net localgroup", "sc ", "reg ", "wmic ",
        "sudo ", "systemctl ", "service ", "iptables "
    ])
    whitelist_mode: bool = False
    whitelisted_commands: List[str] = field(default_factory=list)


@dataclass
class GUIConfig:
    """GUI configuration."""
    theme: str = "dark"
    window_size: str = "800x600"
    font_size: int = 12
    show_console: bool = True
    auto_scroll: bool = True
    max_history: int = 1000


@dataclass
class LoggingConfig:
    """Logging configuration."""
    level: str = "INFO"
    log_dir: str = "logs"
    max_file_size: str = "10 MB"
    retention: str = "30 days"
    enable_console: bool = True
    enable_file: bool = True
    enable_structured: bool = True


@dataclass
class SystemConfig:
    """System-specific configuration."""
    default_shell: str = "auto"  # auto, powershell, bash, cmd
    working_directory: str = "."
    temp_directory: str = "temp"
    max_execution_time: int = 300  # seconds
    enable_auto_completion: bool = True
    enable_history: bool = True
    history_file: str = ".agentic_history"


class ConfigManager:
    """
    Configuration manager for the Agentic Network Helper.
    
    Handles loading, validation, and management of all configuration
    settings from multiple sources (files, environment, defaults).
    """
    
    def __init__(self, config_dir: str = "config"):
        """
        Initialize the configuration manager.
        
        Args:
            config_dir: Directory containing configuration files
        """
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(exist_ok=True)
        
        # Load environment variables
        load_dotenv()
        
        # Initialize configuration sections
        self.stt = STTConfig()
        self.llm = LLMConfig()
        self.safety = SafetyConfig()
        self.gui = GUIConfig()
        self.logging = LoggingConfig()
        self.system = SystemConfig()
        
        # Load configuration
        self._load_config()
        self._load_environment_overrides()
        self._validate_config()
    
    def _load_config(self) -> None:
        """Load configuration from files."""
        config_file = self.config_dir / "settings.yaml"
        
        if config_file.exists():
            try:
                with open(config_file, 'r', encoding='utf-8') as f:
                    config_data = yaml.safe_load(f)
                
                # Update configuration sections
                if 'stt' in config_data:
                    self._update_dataclass(self.stt, config_data['stt'])
                if 'llm' in config_data:
                    self._update_dataclass(self.llm, config_data['llm'])
                if 'safety' in config_data:
                    self._update_dataclass(self.safety, config_data['safety'])
                if 'gui' in config_data:
                    self._update_dataclass(self.gui, config_data['gui'])
                if 'logging' in config_data:
                    self._update_dataclass(self.logging, config_data['logging'])
                if 'system' in config_data:
                    self._update_dataclass(self.system, config_data['system'])
                
                logger.info(f"Configuration loaded from {config_file}")
            except Exception as e:
                logger.error(f"Error loading configuration: {e}")
        else:
            logger.info("No configuration file found, using defaults")
    
    def _load_environment_overrides(self) -> None:
        """Load configuration overrides from environment variables."""
        # STT overrides
        if os.getenv('AGENTIC_STT_ENGINE'):
            self.stt.engine = os.getenv('AGENTIC_STT_ENGINE')
        if os.getenv('AGENTIC_STT_LANGUAGE'):
            self.stt.language = os.getenv('AGENTIC_STT_LANGUAGE')
        if os.getenv('AGENTIC_WHISPER_MODEL'):
            self.stt.whisper_model = os.getenv('AGENTIC_WHISPER_MODEL')
        
        # LLM overrides
        if os.getenv('AGENTIC_LLM_PROVIDER'):
            self.llm.provider = os.getenv('AGENTIC_LLM_PROVIDER')
        if os.getenv('AGENTIC_LLM_MODEL'):
            self.llm.model = os.getenv('AGENTIC_LLM_MODEL')
        if os.getenv('AGENTIC_OLLAMA_URL'):
            self.llm.ollama_url = os.getenv('AGENTIC_OLLAMA_URL')
        if os.getenv('OPENAI_API_KEY'):
            self.llm.openai_api_key = os.getenv('OPENAI_API_KEY')
        if os.getenv('ANTHROPIC_API_KEY'):
            self.llm.anthropic_api_key = os.getenv('ANTHROPIC_API_KEY')
        
        # Safety overrides
        if os.getenv('AGENTIC_REQUIRE_CONFIRMATION'):
            self.safety.require_confirmation = os.getenv('AGENTIC_REQUIRE_CONFIRMATION').lower() == 'true'
        if os.getenv('AGENTIC_MAX_RISK_SCORE'):
            self.safety.max_risk_score = float(os.getenv('AGENTIC_MAX_RISK_SCORE'))
        
        # Logging overrides
        if os.getenv('AGENTIC_LOG_LEVEL'):
            self.logging.level = os.getenv('AGENTIC_LOG_LEVEL')
        if os.getenv('AGENTIC_LOG_DIR'):
            self.logging.log_dir = os.getenv('AGENTIC_LOG_DIR')
    
    def _update_dataclass(self, dataclass_instance: Any, data: Dict[str, Any]) -> None:
        """Update a dataclass instance with new data."""
        for key, value in data.items():
            if hasattr(dataclass_instance, key):
                setattr(dataclass_instance, key, value)
    
    def _validate_config(self) -> None:
        """Validate configuration settings."""
        # Validate STT configuration
        if self.stt.engine not in ['whisper', 'google', 'azure', 'sphinx']:
            logger.warning(f"Unknown STT engine: {self.stt.engine}")
        
        # Validate LLM configuration
        if self.llm.provider not in ['ollama', 'openai', 'anthropic']:
            logger.warning(f"Unknown LLM provider: {self.llm.provider}")
        
        # Validate safety configuration
        if not 0 <= self.safety.max_risk_score <= 1:
            logger.warning(f"Invalid max risk score: {self.safety.max_risk_score}")
            self.safety.max_risk_score = 0.7
        
        # Validate logging configuration
        valid_log_levels = ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL']
        if self.logging.level.upper() not in valid_log_levels:
            logger.warning(f"Invalid log level: {self.logging.level}")
            self.logging.level = 'INFO'
    
    def save_config(self) -> None:
        """Save current configuration to file."""
        config_data = {
            'stt': self._dataclass_to_dict(self.stt),
            'llm': self._dataclass_to_dict(self.llm),
            'safety': self._dataclass_to_dict(self.safety),
            'gui': self._dataclass_to_dict(self.gui),
            'logging': self._dataclass_to_dict(self.logging),
            'system': self._dataclass_to_dict(self.system)
        }
        
        config_file = self.config_dir / "settings.yaml"
        try:
            with open(config_file, 'w', encoding='utf-8') as f:
                yaml.dump(config_data, f, default_flow_style=False, indent=2)
            logger.info(f"Configuration saved to {config_file}")
        except Exception as e:
            logger.error(f"Error saving configuration: {e}")
    
    def _dataclass_to_dict(self, dataclass_instance: Any) -> Dict[str, Any]:
        """Convert a dataclass instance to dictionary."""
        result = {}
        for field_name in dataclass_instance.__dataclass_fields__:
            value = getattr(dataclass_instance, field_name)
            if value is not None:
                result[field_name] = value
        return result
    
    def get_config_summary(self) -> Dict[str, Any]:
        """Get a summary of current configuration."""
        return {
            'stt': {
                'engine': self.stt.engine,
                'language': self.stt.language,
                'model': self.stt.whisper_model if self.stt.engine == 'whisper' else 'N/A'
            },
            'llm': {
                'provider': self.llm.provider,
                'model': self.llm.model,
                'temperature': self.llm.temperature
            },
            'safety': {
                'require_confirmation': self.safety.require_confirmation,
                'max_risk_score': self.safety.max_risk_score,
                'whitelist_mode': self.safety.whitelist_mode
            },
            'logging': {
                'level': self.logging.level,
                'log_dir': self.logging.log_dir
            },
            'system': {
                'default_shell': self.system.default_shell,
                'working_directory': self.system.working_directory
            }
        }
    
    def create_default_config(self) -> None:
        """Create a default configuration file."""
        default_config = {
            'stt': {
                'engine': 'whisper',
                'language': 'en-US',
                'timeout': 30,
                'sample_rate': 16000,
                'whisper_model': 'base'
            },
            'llm': {
                'provider': 'ollama',
                'model': 'llama2',
                'temperature': 0.1,
                'max_tokens': 1000,
                'ollama_url': 'http://localhost:11434'
            },
            'safety': {
                'require_confirmation': True,
                'max_risk_score': 0.7,
                'whitelist_mode': False,
                'blocked_commands': [
                    'rm -rf /', 'del /s /q c:\\', 'format', 'dd if=/dev/zero',
                    'mkfs', 'fdisk', 'parted', 'shutdown', 'halt', 'reboot'
                ]
            },
            'gui': {
                'theme': 'dark',
                'window_size': '800x600',
                'font_size': 12,
                'show_console': True
            },
            'logging': {
                'level': 'INFO',
                'log_dir': 'logs',
                'max_file_size': '10 MB',
                'retention': '30 days'
            },
            'system': {
                'default_shell': 'auto',
                'working_directory': '.',
                'temp_directory': 'temp',
                'max_execution_time': 300
            }
        }
        
        config_file = self.config_dir / "settings.yaml"
        try:
            with open(config_file, 'w', encoding='utf-8') as f:
                yaml.dump(default_config, f, default_flow_style=False, indent=2)
            logger.info(f"Default configuration created at {config_file}")
        except Exception as e:
            logger.error(f"Error creating default configuration: {e}")
    
    def reload_config(self) -> None:
        """Reload configuration from files."""
        self._load_config()
        self._load_environment_overrides()
        self._validate_config()
        logger.info("Configuration reloaded")


# Global configuration instance
_config_manager: Optional[ConfigManager] = None


def get_config() -> ConfigManager:
    """
    Get the global configuration manager instance.
    
    Returns:
        Global ConfigManager instance
    """
    global _config_manager
    if _config_manager is None:
        _config_manager = ConfigManager()
    return _config_manager


def get_stt_config() -> STTConfig:
    """Get STT configuration."""
    return get_config().stt


def get_llm_config() -> LLMConfig:
    """Get LLM configuration."""
    return get_config().llm


def get_safety_config() -> SafetyConfig:
    """Get safety configuration."""
    return get_config().safety


def get_gui_config() -> GUIConfig:
    """Get GUI configuration."""
    return get_config().gui


def get_logging_config() -> LoggingConfig:
    """Get logging configuration."""
    return get_config().logging


def get_system_config() -> SystemConfig:
    """Get system configuration."""
    return get_config().system
