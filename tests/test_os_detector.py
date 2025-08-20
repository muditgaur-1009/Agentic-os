"""
Tests for OS Detector Module

This module contains unit tests for the OS detection and compatibility
functionality.
"""

import pytest
import platform
import os
from unittest.mock import patch, MagicMock

from agentic_os.utils.os_detector import OSDetector, OSType, ShellType, OSInfo


class TestOSDetector:
    """Test cases for OSDetector class."""
    
    def test_os_detection(self):
        """Test OS detection functionality."""
        detector = OSDetector()
        os_info = detector.get_os_info()
        
        assert isinstance(os_info, OSInfo)
        assert isinstance(os_info.os_type, OSType)
        assert isinstance(os_info.shell_type, ShellType)
        assert os_info.name == platform.system()
        assert os_info.version == platform.version()
        assert os_info.architecture == platform.machine()
    
    def test_os_type_enum(self):
        """Test OS type enumeration."""
        assert OSType.WINDOWS.value == "windows"
        assert OSType.LINUX.value == "linux"
        assert OSType.MACOS.value == "macos"
        assert OSType.UNKNOWN.value == "unknown"
    
    def test_shell_type_enum(self):
        """Test shell type enumeration."""
        assert ShellType.CMD.value == "cmd"
        assert ShellType.POWERSHELL.value == "powershell"
        assert ShellType.BASH.value == "bash"
        assert ShellType.ZSH.value == "zsh"
        assert ShellType.FISH.value == "fish"
    
    def test_os_type_methods(self):
        """Test OS type checking methods."""
        detector = OSDetector()
        
        # These should match the actual OS
        if platform.system().lower() == "windows":
            assert detector.is_windows()
            assert not detector.is_linux()
            assert not detector.is_macos()
        elif platform.system().lower() == "linux":
            assert detector.is_linux()
            assert not detector.is_windows()
            assert not detector.is_macos()
        elif platform.system().lower() == "darwin":
            assert detector.is_macos()
            assert not detector.is_windows()
            assert not detector.is_linux()
    
    def test_shell_detection(self):
        """Test shell detection."""
        detector = OSDetector()
        shell_type = detector.get_shell_type()
        shell_path = detector.get_shell_path()
        
        assert isinstance(shell_type, ShellType)
        assert isinstance(shell_path, str)
        assert len(shell_path) > 0
    
    def test_available_shells(self):
        """Test available shells detection."""
        detector = OSDetector()
        shells = detector.get_available_shells()
        
        assert isinstance(shells, list)
        assert len(shells) > 0
        assert all(isinstance(shell, ShellType) for shell in shells)
    
    def test_command_prefix(self):
        """Test command prefix generation."""
        detector = OSDetector()
        
        # Test default shell
        prefix = detector.get_command_prefix()
        assert isinstance(prefix, list)
        assert len(prefix) > 0
        
        # Test specific shells
        for shell_type in ShellType:
            prefix = detector.get_command_prefix(shell_type)
            assert isinstance(prefix, list)
            assert len(prefix) > 0
    
    def test_environment_variables(self):
        """Test environment variables retrieval."""
        detector = OSDetector()
        env_vars = detector.get_environment_variables()
        
        assert isinstance(env_vars, dict)
        assert len(env_vars) > 0
    
    def test_system_info(self):
        """Test system information retrieval."""
        detector = OSDetector()
        sys_info = detector.get_system_info()
        
        assert isinstance(sys_info, dict)
        assert "os_name" in sys_info
        assert "os_version" in sys_info
        assert "architecture" in sys_info
        assert "shell_type" in sys_info
        assert "shell_path" in sys_info
    
    def test_os_specific_commands(self):
        """Test OS-specific command mappings."""
        detector = OSDetector()
        commands = detector.get_os_specific_commands()
        
        assert isinstance(commands, dict)
        assert len(commands) > 0
        
        # Check for common commands
        assert "list_files" in commands
        assert "process_list" in commands
        assert "network_connections" in commands
    
    def test_command_validation(self):
        """Test command validation."""
        detector = OSDetector()
        
        # Test safe commands
        is_safe, reason = detector.validate_command("ls -la")
        assert is_safe
        assert "safe" in reason.lower()
        
        # Test dangerous commands
        is_safe, reason = detector.validate_command("rm -rf /")
        assert not is_safe
        assert "dangerous" in reason.lower()
    
    def test_system_resources(self):
        """Test system resources monitoring."""
        detector = OSDetector()
        resources = detector.get_system_resources()
        
        assert isinstance(resources, dict)
        # Resources might be empty if psutil fails, but should be a dict
        if resources:
            assert "cpu_percent" in resources or "memory_percent" in resources
    
    def test_network_interfaces(self):
        """Test network interface detection."""
        detector = OSDetector()
        interfaces = detector.get_network_interfaces()
        
        assert isinstance(interfaces, list)
        # Should have at least one interface (loopback)
        assert len(interfaces) > 0
    
    @patch('os.geteuid')
    def test_admin_privileges_unix(self, mock_geteuid):
        """Test admin privileges detection on Unix systems."""
        mock_geteuid.return_value = 0  # Root user
        
        with patch('platform.system', return_value='Linux'):
            detector = OSDetector()
            assert detector.is_admin()
        
        mock_geteuid.return_value = 1000  # Regular user
        
        with patch('platform.system', return_value='Linux'):
            detector = OSDetector()
            assert not detector.is_admin()
    
    @patch('ctypes.windll.shell32.IsUserAnAdmin')
    def test_admin_privileges_windows(self, mock_is_admin):
        """Test admin privileges detection on Windows."""
        mock_is_admin.return_value = 1  # Admin user
        
        with patch('platform.system', return_value='Windows'):
            detector = OSDetector()
            assert detector.is_admin()
        
        mock_is_admin.return_value = 0  # Regular user
        
        with patch('platform.system', return_value='Windows'):
            detector = OSDetector()
            assert not detector.is_admin()


class TestOSInfo:
    """Test cases for OSInfo dataclass."""
    
    def test_os_info_creation(self):
        """Test OSInfo dataclass creation."""
        os_info = OSInfo(
            os_type=OSType.LINUX,
            name="Linux",
            version="5.4.0",
            architecture="x86_64",
            shell_type=ShellType.BASH,
            shell_path="/bin/bash",
            user_home="/home/user",
            temp_dir="/tmp",
            is_admin=False,
            is_virtual_machine=False
        )
        
        assert os_info.os_type == OSType.LINUX
        assert os_info.name == "Linux"
        assert os_info.version == "5.4.0"
        assert os_info.architecture == "x86_64"
        assert os_info.shell_type == ShellType.BASH
        assert os_info.shell_path == "/bin/bash"
        assert os_info.user_home == "/home/user"
        assert os_info.temp_dir == "/tmp"
        assert os_info.is_admin is False
        assert os_info.is_virtual_machine is False


if __name__ == "__main__":
    pytest.main([__file__])
