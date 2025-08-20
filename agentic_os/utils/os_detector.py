"""
OS Detection and Compatibility Module

This module provides comprehensive OS detection, compatibility checking,
and OS-specific operation handling for the Agentic Network Helper.
"""

import os
import sys
import platform
import subprocess
import psutil
from typing import Dict, List, Optional, Tuple
from enum import Enum
from dataclasses import dataclass
from loguru import logger


class OSType(Enum):
    """Supported operating system types."""
    WINDOWS = "windows"
    LINUX = "linux"
    MACOS = "macos"
    UNKNOWN = "unknown"


class ShellType(Enum):
    """Available shell types for command execution."""
    CMD = "cmd"
    POWERSHELL = "powershell"
    BASH = "bash"
    ZSH = "zsh"
    FISH = "fish"


@dataclass
class OSInfo:
    """Operating system information container."""
    os_type: OSType
    name: str
    version: str
    architecture: str
    shell_type: ShellType
    shell_path: str
    user_home: str
    temp_dir: str
    is_admin: bool
    is_virtual_machine: bool


class OSDetector:
    """
    Comprehensive OS detection and compatibility management.
    
    This class provides methods to detect the current operating system,
    determine available shells, check system capabilities, and provide
    OS-specific command mappings.
    """
    
    def __init__(self):
        self._os_info: Optional[OSInfo] = None
        self._detect_os()
    
    def _detect_os(self) -> None:
        """Detect and store OS information."""
        system = platform.system().lower()
        
        if system == "windows":
            os_type = OSType.WINDOWS
            shell_type = ShellType.POWERSHELL
            shell_path = self._find_powershell_path()
        elif system == "linux":
            os_type = OSType.LINUX
            shell_type = ShellType.BASH
            shell_path = self._find_bash_path()
        elif system == "darwin":
            os_type = OSType.MACOS
            shell_type = ShellType.ZSH
            shell_path = self._find_zsh_path()
        else:
            os_type = OSType.UNKNOWN
            shell_type = ShellType.BASH
            shell_path = "/bin/bash"
        
        self._os_info = OSInfo(
            os_type=os_type,
            name=platform.system(),
            version=platform.version(),
            architecture=platform.machine(),
            shell_type=shell_type,
            shell_path=shell_path,
            user_home=os.path.expanduser("~"),
            temp_dir=os.path.join(os.path.expanduser("~"), "temp"),
            is_admin=self._check_admin_privileges(),
            is_virtual_machine=self._detect_virtual_machine()
        )
        
        logger.info(f"Detected OS: {self._os_info.name} {self._os_info.version}")
        logger.info(f"Shell: {self._os_info.shell_type.value} at {self._os_info.shell_path}")
    
    def _find_powershell_path(self) -> str:
        """Find PowerShell executable path on Windows."""
        try:
            result = subprocess.run(
                ["where", "powershell"], 
                capture_output=True, 
                text=True, 
                shell=True
            )
            if result.returncode == 0:
                return result.stdout.strip().split('\n')[0]
        except Exception:
            pass
        return "powershell.exe"
    
    def _find_bash_path(self) -> str:
        """Find bash executable path on Linux."""
        for path in ["/bin/bash", "/usr/bin/bash", "/usr/local/bin/bash"]:
            if os.path.exists(path):
                return path
        return "/bin/bash"
    
    def _find_zsh_path(self) -> str:
        """Find zsh executable path on macOS."""
        for path in ["/bin/zsh", "/usr/bin/zsh"]:
            if os.path.exists(path):
                return path
        return "/bin/zsh"
    
    def _check_admin_privileges(self) -> bool:
        """Check if the current process has administrative privileges."""
        try:
            if self.get_os_type() == OSType.WINDOWS:
                import ctypes
                return ctypes.windll.shell32.IsUserAnAdmin() != 0
            else:
                return os.geteuid() == 0
        except Exception:
            return False
    
    def _detect_virtual_machine(self) -> bool:
        """Detect if running in a virtual machine."""
        try:
            if self.get_os_type() == OSType.WINDOWS:
                # Check for common VM indicators on Windows
                vm_indicators = [
                    "VMware", "VirtualBox", "QEMU", "Xen", "Hyper-V"
                ]
                system_info = subprocess.run(
                    ["systeminfo"], 
                    capture_output=True, 
                    text=True, 
                    shell=True
                )
                if system_info.returncode == 0:
                    return any(indicator in system_info.stdout for indicator in vm_indicators)
            else:
                # Check for VM indicators on Unix-like systems
                vm_indicators = [
                    "/proc/scsi/scsi", "/sys/class/dmi/id/product_name"
                ]
                for indicator in vm_indicators:
                    if os.path.exists(indicator):
                        try:
                            with open(indicator, 'r') as f:
                                content = f.read().lower()
                                if any(vm in content for vm in ["vmware", "virtualbox", "qemu", "xen"]):
                                    return True
                        except Exception:
                            continue
        except Exception:
            pass
        return False
    
    def get_os_info(self) -> OSInfo:
        """Get complete OS information."""
        return self._os_info
    
    def get_os_type(self) -> OSType:
        """Get the current OS type."""
        return self._os_info.os_type
    
    def get_shell_type(self) -> ShellType:
        """Get the current shell type."""
        return self._os_info.shell_type
    
    def get_shell_path(self) -> str:
        """Get the current shell executable path."""
        return self._os_info.shell_path
    
    def is_windows(self) -> bool:
        """Check if running on Windows."""
        return self._os_info.os_type == OSType.WINDOWS
    
    def is_linux(self) -> bool:
        """Check if running on Linux."""
        return self._os_info.os_type == OSType.LINUX
    
    def is_macos(self) -> bool:
        """Check if running on macOS."""
        return self._os_info.os_type == OSType.MACOS
    
    def is_admin(self) -> bool:
        """Check if running with administrative privileges."""
        return self._os_info.is_admin
    
    def get_available_shells(self) -> List[ShellType]:
        """Get list of available shells on the system."""
        available_shells = []
        
        if self.is_windows():
            available_shells.extend([ShellType.CMD, ShellType.POWERSHELL])
        else:
            # Check for common Unix shells
            shells = [
                (ShellType.BASH, ["/bin/bash", "/usr/bin/bash"]),
                (ShellType.ZSH, ["/bin/zsh", "/usr/bin/zsh"]),
                (ShellType.FISH, ["/bin/fish", "/usr/bin/fish"])
            ]
            
            for shell_type, paths in shells:
                if any(os.path.exists(path) for path in paths):
                    available_shells.append(shell_type)
        
        return available_shells
    
    def get_command_prefix(self, shell_type: Optional[ShellType] = None) -> List[str]:
        """Get command prefix for the specified shell type."""
        if shell_type is None:
            shell_type = self._os_info.shell_type
        
        if shell_type == ShellType.POWERSHELL:
            return [self._os_info.shell_path, "-Command"]
        elif shell_type == ShellType.CMD:
            return ["cmd", "/c"]
        else:
            return [self._os_info.shell_path, "-c"]
    
    def get_environment_variables(self) -> Dict[str, str]:
        """Get current environment variables."""
        return dict(os.environ)
    
    def get_system_info(self) -> Dict[str, str]:
        """Get comprehensive system information."""
        return {
            "os_name": self._os_info.name,
            "os_version": self._os_info.version,
            "architecture": self._os_info.architecture,
            "shell_type": self._os_info.shell_type.value,
            "shell_path": self._os_info.shell_path,
            "user_home": self._os_info.user_home,
            "temp_dir": self._os_info.temp_dir,
            "is_admin": str(self._os_info.is_admin),
            "is_vm": str(self._os_info.is_virtual_machine),
            "python_version": sys.version,
            "cpu_count": str(psutil.cpu_count()),
            "memory_total": str(psutil.virtual_memory().total)
        }
    
    def get_os_specific_commands(self) -> Dict[str, str]:
        """Get OS-specific command mappings."""
        if self.is_windows():
            return {
                "list_files": "dir",
                "list_files_detailed": "dir /a",
                "find_files": "dir /s /b",
                "process_list": "tasklist",
                "kill_process": "taskkill /f /pid",
                "network_connections": "netstat -an",
                "disk_usage": "wmic logicaldisk get size,freespace,caption",
                "system_info": "systeminfo",
                "services": "sc query",
                "environment": "set"
            }
        else:
            return {
                "list_files": "ls -la",
                "list_files_detailed": "ls -lah",
                "find_files": "find . -type f",
                "process_list": "ps aux",
                "kill_process": "kill -9",
                "network_connections": "netstat -tuln",
                "disk_usage": "df -h",
                "system_info": "uname -a",
                "services": "systemctl list-units --type=service",
                "environment": "env"
            }
    
    def validate_command(self, command: str) -> Tuple[bool, str]:
        """
        Validate if a command is safe and appropriate for the current OS.
        
        Args:
            command: The command to validate
            
        Returns:
            Tuple of (is_valid, reason)
        """
        # Define dangerous commands that should be blocked
        dangerous_patterns = [
            r"rm\s+-rf\s+/",
            r"del\s+/s\s+/q\s+c:\\",
            r"format\s+",
            r"dd\s+if=/dev/zero",
            r"mkfs\.",
            r"fdisk\s+",
            r"parted\s+",
            r"shutdown\s+",
            r"halt\s+",
            r"reboot\s+"
        ]
        
        import re
        for pattern in dangerous_patterns:
            if re.search(pattern, command, re.IGNORECASE):
                return False, f"Command contains dangerous pattern: {pattern}"
        
        # Check if command requires admin privileges
        admin_commands = [
            "net user", "net localgroup", "sc ", "reg ", "wmic ",
            "sudo ", "systemctl ", "service ", "iptables "
        ]
        
        if any(cmd in command.lower() for cmd in admin_commands):
            if not self.is_admin():
                return False, "Command requires administrative privileges"
        
        return True, "Command is safe"
    
    def get_system_resources(self) -> Dict[str, float]:
        """Get current system resource usage."""
        try:
            cpu_percent = psutil.cpu_percent(interval=1)
            memory = psutil.virtual_memory()
            disk = psutil.disk_usage('/')
            
            return {
                "cpu_percent": cpu_percent,
                "memory_percent": memory.percent,
                "memory_used": memory.used,
                "memory_total": memory.total,
                "disk_percent": disk.percent,
                "disk_used": disk.used,
                "disk_total": disk.total
            }
        except Exception as e:
            logger.error(f"Error getting system resources: {e}")
            return {}
    
    def get_network_interfaces(self) -> List[Dict[str, str]]:
        """Get network interface information."""
        interfaces = []
        try:
            for interface, addrs in psutil.net_if_addrs().items():
                interface_info = {
                    "name": interface,
                    "addresses": []
                }
                
                for addr in addrs:
                    interface_info["addresses"].append({
                        "family": str(addr.family),
                        "address": addr.address,
                        "netmask": addr.netmask,
                        "broadcast": addr.broadcast
                    })
                
                interfaces.append(interface_info)
        except Exception as e:
            logger.error(f"Error getting network interfaces: {e}")
        
        return interfaces


# Global instance for easy access
os_detector = OSDetector()
