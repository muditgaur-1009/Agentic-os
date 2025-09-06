import subprocess
import psutil
import win32api
import win32con
import win32gui
import win32process
import wmi
import json
import time
import threading
import schedule
import sqlite3
import os
import sys
import ctypes
import winreg
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict
import speech_recognition as sr
import pyttsx3
from langchain.prompts import FewShotChatMessagePromptTemplate, ChatPromptTemplate
from langchain_community.chat_models import ChatOllama
import re
import logging

@dataclass
class SystemStatus:
    """System status information"""
    cpu_usage: float
    memory_usage: float
    disk_usage: Dict[str, float]
    network_activity: Dict[str, int]
    running_processes: int
    temperature: Optional[float]
    battery_level: Optional[float]
    uptime: str

@dataclass
class JarvisCommand:
    """Enhanced command with execution context"""
    command: str
    category: str
    priority: int
    requires_admin: bool
    estimated_time: float
    safety_level: str  # LOW, MEDIUM, HIGH, CRITICAL
    dependencies: List[str]
    rollback_command: Optional[str]

class AdvancedWindowsJarvis:
    def __init__(self, model_name: str = "llama3.2:1b", voice_enabled: bool = True):
        """Initialize JARVIS-like system controller"""
        
        # Setup logging
        self._setup_logging()
        self.logger = logging.getLogger(__name__)
        
        # Core components
        self.model_name = model_name
        self.voice_enabled = voice_enabled
        self.is_admin = self._check_admin_privileges()
        
        # Initialize voice components
        if voice_enabled:
            self._setup_voice()
        
        # Initialize AI model
        self._setup_ai_model()
        
        # System monitoring
        self.wmi_client = wmi.WMI()
        self.system_monitor = SystemMonitor()
        
        # Task scheduler and automation
        self.task_scheduler = TaskScheduler()
        self.automation_engine = AutomationEngine()
        
        # Security and safety
        self.security_manager = SecurityManager()
        
        # Database for learning and context
        self._setup_database()
        
        # Advanced command categories
        self._setup_command_categories()
        
        # Start background monitoring
        self._start_background_services()
        
        self.speak("JARVIS system initialized. All systems operational.")
    
    def _setup_logging(self):
        """Setup comprehensive logging"""
        log_dir = Path.home() / '.jarvis' / 'logs'
        log_dir.mkdir(parents=True, exist_ok=True)
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_dir / f'jarvis_{datetime.now().strftime("%Y%m%d")}.log'),
                logging.StreamHandler()
            ]
        )
    
    def _check_admin_privileges(self) -> bool:
        """Check if running with administrator privileges"""
        try:
            return ctypes.windll.shell32.IsUserAnAdmin()
        except:
            return False
    
    def _setup_voice(self):
        """Initialize speech recognition and text-to-speech"""
        try:
            self.recognizer = sr.Recognizer()
            self.microphone = sr.Microphone()
            self.tts_engine = pyttsx3.init()
            
            # Configure TTS voice
            voices = self.tts_engine.getProperty('voices')
            for voice in voices:
                if 'david' in voice.name.lower() or 'male' in voice.name.lower():
                    self.tts_engine.setProperty('voice', voice.id)
                    break
            
            self.tts_engine.setProperty('rate', 180)
            self.tts_engine.setProperty('volume', 0.9)
            
        except Exception as e:
            self.logger.error(f"Voice setup failed: {e}")
            self.voice_enabled = False
    
    def _setup_ai_model(self):
        """Initialize enhanced AI model with system context"""
        self.llm = ChatOllama(
            model=self.model_name,
            temperature=0.1,
            num_predict=200,
        )
        
        # Advanced command examples for JARVIS
        self.jarvis_examples = [
            # System Control
            {"input": "show me system performance", "output": "SYSTEM_STATUS"},
            {"input": "what processes are consuming most CPU", "output": "ANALYZE_PROCESSES"},
            {"input": "optimize system performance", "output": "OPTIMIZE_SYSTEM"},
            {"input": "clean temporary files", "output": "CLEANUP_SYSTEM"},
            
            # Application Control
            {"input": "open Google Chrome", "output": "START chrome.exe"},
            {"input": "close all browser windows", "output": "KILL_PROCESS chrome.exe firefox.exe edge.exe"},
            {"input": "minimize all windows", "output": "MINIMIZE_ALL"},
            {"input": "switch to next window", "output": "ALT_TAB"},
            
            # File Management
            {"input": "organize my desktop", "output": "ORGANIZE_DESKTOP"},
            {"input": "backup important documents", "output": "BACKUP_DOCUMENTS"},
            {"input": "find duplicate files", "output": "FIND_DUPLICATES"},
            {"input": "encrypt sensitive files", "output": "ENCRYPT_FILES"},
            
            # Network & Security
            {"input": "scan network for devices", "output": "NETWORK_SCAN"},
            {"input": "check for security threats", "output": "SECURITY_SCAN"},
            {"input": "monitor network traffic", "output": "MONITOR_NETWORK"},
            {"input": "block suspicious websites", "output": "UPDATE_FIREWALL"},
            
            # Automation
            {"input": "schedule daily system backup", "output": "SCHEDULE backup_task daily 02:00"},
            {"input": "remind me to take a break every hour", "output": "SCHEDULE reminder_break hourly"},
            {"input": "automatically update software", "output": "AUTO_UPDATE_SOFTWARE"},
            
            # Monitoring & Analytics
            {"input": "analyze system logs", "output": "ANALYZE_LOGS"},
            {"input": "predict system maintenance", "output": "PREDICT_MAINTENANCE"},
            {"input": "generate performance report", "output": "GENERATE_REPORT"},
            
            # Advanced Operations
            {"input": "create virtual machine", "output": "CREATE_VM"},
            {"input": "manage Windows services", "output": "SERVICE_MANAGER"},
            {"input": "configure power settings", "output": "POWER_MANAGEMENT"},
            {"input": "setup development environment", "output": "SETUP_DEV_ENV"},
        ]
        
        self._build_jarvis_prompt()
    
    def _build_jarvis_prompt(self):
        """Build JARVIS-specific prompt template"""
        example_prompt = ChatPromptTemplate.from_messages([
            ("human", "{input}"),
            ("ai", "{output}")
        ])
        
        few_shot_prompt = FewShotChatMessagePromptTemplate(
            example_prompt=example_prompt,
            examples=self.jarvis_examples
        )
        
        system_prompt = f"""You are JARVIS - an advanced AI system controller for Windows. You have complete system access and can perform complex operations.

AVAILABLE COMMAND TYPES:
1. SYSTEM_* - System monitoring and control
2. START/KILL_PROCESS - Application management  
3. SCHEDULE - Task automation
4. ANALYZE_* - Data analysis and insights
5. OPTIMIZE_* - System optimization
6. SECURITY_* - Security operations
7. BACKUP_* - Data protection
8. NETWORK_* - Network operations
9. Custom Windows commands

CONTEXT AWARENESS:
- Current user: Administrator = {self.is_admin}
- System resources: Monitor continuously
- Security level: Maintain high security
- Automation: Support complex workflows

RESPONSE FORMAT:
For system operations: Use special commands (SYSTEM_STATUS, OPTIMIZE_SYSTEM, etc.)
For simple commands: Use Windows CMD syntax
For complex tasks: Break into sub-operations

SAFETY PROTOCOLS:
- Confirm destructive operations
- Maintain system backups
- Monitor resource usage
- Log all operations

You are proactive, intelligent, and anticipate user needs."""

        self.main_prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            few_shot_prompt,
            ("human", "Current system status: {system_status}\nUser request: {task}")
        ])
    
    def _setup_database(self):
        """Initialize learning and context database"""
        db_dir = Path.home() / '.jarvis'
        db_dir.mkdir(exist_ok=True)
        self.db_path = db_dir / 'jarvis_memory.db'
        
        conn = sqlite3.connect(self.db_path)
        conn.executescript('''
            CREATE TABLE IF NOT EXISTS user_patterns (
                id INTEGER PRIMARY KEY,
                command TEXT,
                frequency INTEGER DEFAULT 1,
                last_used TIMESTAMP,
                success_rate REAL,
                context TEXT
            );
            
            CREATE TABLE IF NOT EXISTS system_events (
                id INTEGER PRIMARY KEY,
                timestamp TIMESTAMP,
                event_type TEXT,
                description TEXT,
                system_state TEXT
            );
            
            CREATE TABLE IF NOT EXISTS automation_rules (
                id INTEGER PRIMARY KEY,
                trigger_condition TEXT,
                action TEXT,
                is_active BOOLEAN,
                created_at TIMESTAMP
            );
        ''')
        conn.commit()
        conn.close()
    
    def _setup_command_categories(self):
        """Define advanced command categories"""
        self.command_categories = {
            'SYSTEM_CONTROL': ['performance', 'optimization', 'monitoring'],
            'APPLICATION_MANAGEMENT': ['start', 'stop', 'manage', 'organize'],
            'FILE_OPERATIONS': ['backup', 'cleanup', 'organize', 'secure'],
            'NETWORK_SECURITY': ['scan', 'monitor', 'protect', 'analyze'],
            'AUTOMATION': ['schedule', 'automate', 'workflow', 'rules'],
            'MAINTENANCE': ['update', 'repair', 'optimize', 'diagnose'],
            'DEVELOPMENT': ['deploy', 'build', 'test', 'debug'],
            'MULTIMEDIA': ['convert', 'edit', 'stream', 'capture']
        }
    
    def _start_background_services(self):
        """Start background monitoring and automation services"""
        threading.Thread(target=self._background_monitor, daemon=True).start()
        threading.Thread(target=self._automation_runner, daemon=True).start()
        threading.Thread(target=self._voice_listener, daemon=True).start()
    
    def speak(self, text: str):
        """Text-to-speech output"""
        if self.voice_enabled:
            try:
                print(f"🤖 JARVIS: {text}")
                self.tts_engine.say(text)
                self.tts_engine.runAndWait()
            except:
                print(f"🤖 JARVIS: {text}")
        else:
            print(f"🤖 JARVIS: {text}")
    
    def listen(self) -> Optional[str]:
        """Speech recognition input"""
        if not self.voice_enabled:
            return None
        
        try:
            with self.microphone as source:
                self.recognizer.adjust_for_ambient_noise(source)
                print("🎤 Listening...")
                audio = self.recognizer.listen(source, timeout=5)
                
            command = self.recognizer.recognize_google(audio)
            print(f"👤 User: {command}")
            return command.lower()
            
        except sr.WaitTimeoutError:
            return None
        except sr.UnknownValueError:
            return None
        except Exception as e:
            self.logger.error(f"Speech recognition error: {e}")
            return None
    
    def get_system_status(self) -> SystemStatus:
        """Get comprehensive system status"""
        cpu_usage = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory()
        
        disk_usage = {}
        for partition in psutil.disk_partitions():
            try:
                usage = psutil.disk_usage(partition.mountpoint)
                disk_usage[partition.device] = usage.percent
            except:
                continue
        
        network = psutil.net_io_counters()
        network_activity = {
            'bytes_sent': network.bytes_sent,
            'bytes_recv': network.bytes_recv
        }
        
        boot_time = psutil.boot_time()
        uptime = str(timedelta(seconds=time.time() - boot_time))
        
        # Battery info (if laptop)
        battery_level = None
        try:
            battery = psutil.sensors_battery()
            if battery:
                battery_level = battery.percent
        except:
            pass
        
        return SystemStatus(
            cpu_usage=cpu_usage,
            memory_usage=memory.percent,
            disk_usage=disk_usage,
            network_activity=network_activity,
            running_processes=len(psutil.pids()),
            temperature=None,  # Would need additional sensors
            battery_level=battery_level,
            uptime=uptime.split('.')[0]  # Remove microseconds
        )
    
    def execute_jarvis_command(self, user_input: str) -> Dict[str, Any]:
        """Execute JARVIS command with full system integration"""
        
        # Get current system status for context
        system_status = self.get_system_status()
        status_text = f"CPU: {system_status.cpu_usage}%, Memory: {system_status.memory_usage}%, Processes: {system_status.running_processes}"
        
        # Generate command using AI
        try:
            response = self.llm.invoke(
                self.main_prompt.format_messages(
                    system_status=status_text,
                    task=user_input
                )
            )
            
            command = response.content.strip()
            
        except Exception as e:
            return {"success": False, "error": f"AI processing failed: {e}"}
        
        # Execute based on command type
        return self._execute_command_by_type(command, user_input)
    
    def _execute_command_by_type(self, command: str, original_input: str) -> Dict[str, Any]:
        """Execute command based on its type"""
        
        if command.startswith("SYSTEM_STATUS"):
            return self._handle_system_status()
        
        elif command.startswith("ANALYZE_PROCESSES"):
            return self._analyze_processes()
        
        elif command.startswith("OPTIMIZE_SYSTEM"):
            return self._optimize_system()
        
        elif command.startswith("START "):
            app_name = command.replace("START ", "")
            return self._start_application(app_name)
        
        elif command.startswith("KILL_PROCESS"):
            processes = command.replace("KILL_PROCESS ", "").split()
            return self._kill_processes(processes)
        
        elif command.startswith("SCHEDULE"):
            return self._schedule_task(command)
        
        elif command.startswith("BACKUP_"):
            return self._handle_backup(command)
        
        elif command.startswith("SECURITY_"):
            return self._handle_security(command)
        
        elif command.startswith("NETWORK_"):
            return self._handle_network(command)
        
        else:
            # Regular Windows command
            return self._execute_windows_command(command)
    
    def _handle_system_status(self) -> Dict[str, Any]:
        """Handle system status request"""
        status = self.get_system_status()
        
        self.speak(f"System status: CPU usage {status.cpu_usage}%, "
                  f"Memory usage {status.memory_usage}%, "
                  f"{status.running_processes} processes running. "
                  f"System uptime: {status.uptime}")
        
        return {
            "success": True,
            "data": asdict(status),
            "action": "system_status_displayed"
        }
    
    def _analyze_processes(self) -> Dict[str, Any]:
        """Analyze running processes"""
        processes = []
        for proc in psutil.process_iter(['pid', 'name', 'cpu_percent', 'memory_percent']):
            try:
                processes.append(proc.info)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        
        # Sort by CPU usage
        top_cpu = sorted(processes, key=lambda x: x['cpu_percent'] or 0, reverse=True)[:5]
        top_memory = sorted(processes, key=lambda x: x['memory_percent'] or 0, reverse=True)[:5]
        
        self.speak("Analyzing system processes. Top CPU consumers identified.")
        
        return {
            "success": True,
            "data": {
                "top_cpu_processes": top_cpu,
                "top_memory_processes": top_memory
            },
            "action": "process_analysis_complete"
        }
    
    def _optimize_system(self) -> Dict[str, Any]:
        """Perform system optimization"""
        optimization_tasks = []
        
        # Clear temp files
        try:
            temp_path = os.environ.get('TEMP', '')
            if temp_path:
                result = subprocess.run(['del', '/s', '/q', f'{temp_path}\\*'], 
                                      shell=True, capture_output=True)
                optimization_tasks.append("Temporary files cleaned")
        except:
            pass
        
        # Clear recycle bin
        try:
            subprocess.run(['rd', '/s', '/q', 'C:\\$Recycle.Bin'], 
                          shell=True, capture_output=True)
            optimization_tasks.append("Recycle bin emptied")
        except:
            pass
        
        self.speak("System optimization complete. Performance should be improved.")
        
        return {
            "success": True,
            "data": {"tasks_completed": optimization_tasks},
            "action": "system_optimized"
        }
    
    def _start_application(self, app_name: str) -> Dict[str, Any]:
        """Start application with intelligent path resolution"""
        try:
            # Try direct execution first
            subprocess.Popen(app_name, shell=True)
            self.speak(f"Starting {app_name}")
            
            return {
                "success": True,
                "data": {"application": app_name},
                "action": "application_started"
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"Failed to start {app_name}: {e}"
            }
    
    def _kill_processes(self, process_names: List[str]) -> Dict[str, Any]:
        """Kill specified processes"""
        killed_processes = []
        
        for proc_name in process_names:
            try:
                subprocess.run(['taskkill', '/F', '/IM', proc_name], 
                             capture_output=True)
                killed_processes.append(proc_name)
            except:
                pass
        
        if killed_processes:
            self.speak(f"Terminated processes: {', '.join(killed_processes)}")
        
        return {
            "success": True,
            "data": {"killed_processes": killed_processes},
            "action": "processes_terminated"
        }
    
    def _execute_windows_command(self, command: str) -> Dict[str, Any]:
        """Execute regular Windows command"""
        try:
            result = subprocess.run(command, shell=True, 
                                  capture_output=True, text=True, timeout=30)
            
            return {
                "success": result.returncode == 0,
                "data": {
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                    "return_code": result.returncode
                },
                "action": "command_executed"
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
    
    def _background_monitor(self):
        """Background system monitoring"""
        while True:
            try:
                status = self.get_system_status()
                
                # Alert on high resource usage
                if status.cpu_usage > 90:
                    self.speak("Warning: High CPU usage detected")
                
                if status.memory_usage > 85:
                    self.speak("Warning: High memory usage detected")
                
                time.sleep(30)  # Check every 30 seconds
                
            except Exception as e:
                self.logger.error(f"Background monitor error: {e}")
                time.sleep(60)
    
    def _automation_runner(self):
        """Run scheduled automation tasks"""
        while True:
            try:
                schedule.run_pending()
                time.sleep(1)
            except Exception as e:
                self.logger.error(f"Automation runner error: {e}")
                time.sleep(10)
    
    def _voice_listener(self):
        """Background voice command listener"""
        if not self.voice_enabled:
            return
        
        while True:
            try:
                command = self.listen()
                if command and ("jarvis" in command or "hey computer" in command):
                    # Remove wake word
                    command = command.replace("jarvis", "").replace("hey computer", "").strip()
                    if command:
                        result = self.execute_jarvis_command(command)
                        if not result.get("success"):
                            self.speak("I'm sorry, I couldn't complete that task.")
                            
            except Exception as e:
                self.logger.error(f"Voice listener error: {e}")
                time.sleep(5)
    
    def interactive_mode(self):
        """Advanced interactive JARVIS mode"""
        self.speak("JARVIS interactive mode activated. How may I assist you?")
        
        print("\n" + "="*70)
        print("🤖 JARVIS - Advanced Windows AI Assistant")
        print("="*70)
        print("Voice Control: Say 'Hey JARVIS' or 'Hey Computer' followed by your command")
        print("Text Input: Type your commands below")
        print("Special Commands: 'status', 'optimize', 'analyze', 'quit'")
        print("="*70)
        
        while True:
            try:
                # Get input (text or voice)
                if self.voice_enabled:
                    print("\n🎤 Listening for voice commands... (or type below)")
                
                user_input = input("\n💭 Command: ").strip()
                
                if not user_input:
                    continue
                
                if user_input.lower() in ['quit', 'exit', 'goodbye']:
                    self.speak("JARVIS shutting down. Goodbye.")
                    break
                
                # Execute command
                print("🔄 Processing command...")
                result = self.execute_jarvis_command(user_input)
                
                if result.get("success"):
                    if result.get("data"):
                        print(f"✅ Task completed: {result.get('action', 'Unknown')}")
                    else:
                        print("✅ Command executed successfully")
                else:
                    error = result.get("error", "Unknown error")
                    print(f"❌ Command failed: {error}")
                    self.speak("Command execution failed. Please try again.")
                
            except KeyboardInterrupt:
                self.speak("JARVIS interrupted. Shutting down.")
                break
            except Exception as e:
                print(f"❌ System error: {e}")
                self.speak("A system error occurred. Please try again.")

# Supporting classes (simplified for space)
class SystemMonitor:
    def __init__(self):
        pass

class TaskScheduler:
    def __init__(self):
        pass

class AutomationEngine:
    def __init__(self):
        pass

class SecurityManager:
    def __init__(self):
        pass

def main():
    """Initialize JARVIS system"""
    print("🚀 Initializing JARVIS Advanced System Controller...")
    
    # Check requirements
    if not ctypes.windll.shell32.IsUserAnAdmin():
        print("⚠️  Warning: Running without administrator privileges")
        print("Some advanced features may be limited")
    
    try:
        # Model selection
        models = ["llama3.2:1b", "codellama", "mistral", "llama3", "phi3"]
        print(f"Available models: {', '.join(models)}")
        model_choice = input("Select model (Enter for llama3.2:1b): ").strip() or "llama3.2:1b"
        
        # Voice option
        voice_enabled = input("Enable voice control? (Y/n): ").strip().lower() != 'n'
        
        # Initialize JARVIS
        jarvis = AdvancedWindowsJarvis(
            model_name=model_choice,
            voice_enabled=voice_enabled
        )
        
        # Start interactive mode
        jarvis.interactive_mode()
        
    except Exception as e:
        print(f"❌ JARVIS initialization failed: {e}")
        print("\n🔧 Requirements:")
        print("pip install psutil pywin32 wmi schedule SpeechRecognition pyttsx3")
        print("pip install langchain langchain-community")

if __name__ == "__main__":
    main()