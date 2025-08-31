import os
import json
import asyncio
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from pathlib import Path
import schedule
import time
import threading
from enum import Enum

# LangGraph imports (you'll need to install: pip install langgraph langchain-ollama)
from langgraph.graph import Graph, StateGraph
from langgraph.checkpoint.memory import MemorySaver
from langchain_ollama import OllamaLLM

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('agentic_os.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class AlertLevel(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

@dataclass
class LogEntry:
    timestamp: datetime
    level: str
    message: str
    source: str
    metadata: Dict[str, Any] = None

@dataclass
class Alert:
    id: str
    level: AlertLevel
    message: str
    timestamp: datetime
    source: str
    resolved: bool = False

@dataclass
class ScheduledTask:
    id: str
    name: str
    action: str
    schedule_pattern: str
    enabled: bool = True
    last_run: Optional[datetime] = None

class AgentState:
    """State for the LangGraph agent"""
    def __init__(self):
        self.logs: List[LogEntry] = []
        self.alerts: List[Alert] = []
        self.tasks: List[ScheduledTask] = []
        self.system_status: Dict[str, Any] = {}
        self.analysis_results: Dict[str, Any] = {}

class LogAnalyzer:
    """Core log analysis engine"""
    
    def __init__(self, log_directories: List[str]):
        self.log_directories = log_directories
        self.patterns = {
            'error': ['error', 'exception', 'failed', 'crash'],
            'warning': ['warning', 'warn', 'deprecated'],
            'security': ['unauthorized', 'breach', 'attack', 'suspicious'],
            'performance': ['slow', 'timeout', 'memory', 'cpu']
        }
    
    def parse_log_file(self, file_path: str) -> List[LogEntry]:
        """Parse a log file and extract structured log entries"""
        entries = []
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                for line_num, line in enumerate(f, 1):
                    if line.strip():
                        entry = self._parse_log_line(line, file_path, line_num)
                        if entry:
                            entries.append(entry)
        except Exception as e:
            logger.error(f"Error parsing log file {file_path}: {e}")
        return entries
    
    def _parse_log_line(self, line: str, source: str, line_num: int) -> Optional[LogEntry]:
        """Parse a single log line into a LogEntry"""
        try:
            # Try to extract timestamp (common formats)
            timestamp = datetime.now()
            level = "INFO"
            message = line.strip()
            
            # Simple parsing - you can enhance this based on your log format
            if "ERROR" in line.upper():
                level = "ERROR"
            elif "WARN" in line.upper():
                level = "WARNING"
            elif "DEBUG" in line.upper():
                level = "DEBUG"
            
            return LogEntry(
                timestamp=timestamp,
                level=level,
                message=message,
                source=f"{source}:{line_num}",
                metadata={"line_number": line_num}
            )
        except Exception:
            return None
    
    def analyze_patterns(self, entries: List[LogEntry]) -> Dict[str, Any]:
        """Analyze log entries for patterns and anomalies"""
        analysis = {
            'total_entries': len(entries),
            'levels': {},
            'patterns_found': {},
            'anomalies': [],
            'time_distribution': {}
        }
        
        for entry in entries:
            # Count by level
            analysis['levels'][entry.level] = analysis['levels'].get(entry.level, 0) + 1
            
            # Check for patterns
            for pattern_type, keywords in self.patterns.items():
                if any(keyword in entry.message.lower() for keyword in keywords):
                    if pattern_type not in analysis['patterns_found']:
                        analysis['patterns_found'][pattern_type] = []
                    analysis['patterns_found'][pattern_type].append(entry)
        
        return analysis

class NotificationManager:
    """Handles OS-level notifications"""
    
    @staticmethod
    def send_notification(title: str, message: str, level: AlertLevel = AlertLevel.LOW):
        """Send OS notification using various methods"""
        try:
            # Try different notification methods based on OS
            if os.name == 'nt':  # Windows
                import win10toast
                toaster = win10toast.ToastNotifier()
                toaster.show_toast(title, message, duration=10)
            elif os.name == 'posix':  # Linux/Mac
                if os.system('which notify-send') == 0:  # Linux
                    urgency = 'normal'
                    if level in [AlertLevel.HIGH, AlertLevel.CRITICAL]:
                        urgency = 'critical'
                    os.system(f'notify-send -u {urgency} "{title}" "{message}"')
                else:  # Mac
                    os.system(f'osascript -e \'display notification "{message}" with title "{title}"\'')
            
            # Also log the notification
            logger.info(f"NOTIFICATION [{level.value.upper()}]: {title} - {message}")
            
        except Exception as e:
            logger.error(f"Failed to send notification: {e}")
            # Fallback to console
            print(f"\n🔔 ALERT [{level.value.upper()}]: {title}")
            print(f"📝 {message}\n")

class OllamaAgent:
    """Agent powered by Ollama for intelligent log analysis"""
    
    def __init__(self, model_name: str = "llama3.2:1b"):
        self.llm = OllamaLLM(model=model_name)
    
    async def analyze_logs_with_ai(self, log_data: Dict[str, Any]) -> Dict[str, Any]:
        """Use Ollama to perform intelligent log analysis"""
        prompt = f"""
        Analyze the following log data and provide insights:
        
        Total Entries: {log_data.get('total_entries', 0)}
        Error Levels: {log_data.get('levels', {})}
        Patterns Found: {list(log_data.get('patterns_found', {}).keys())}
        
        Please provide:
        1. Risk assessment (low/medium/high/critical)
        2. Key issues identified
        3. Recommended actions
        4. Priority level for each issue
        
        Respond in JSON format.
        """
        
        try:
            response = await self.llm.ainvoke(prompt)
            # Parse AI response (you might need to clean this up based on your model's output)
            return {
                "ai_analysis": response,
                "risk_level": self._extract_risk_level(response),
                "recommendations": self._extract_recommendations(response)
            }
        except Exception as e:
            logger.error(f"AI analysis failed: {e}")
            return {"ai_analysis": "Analysis failed", "risk_level": "unknown"}
    
    def _extract_risk_level(self, response: str) -> str:
        """Extract risk level from AI response"""
        response_lower = response.lower()
        if "critical" in response_lower:
            return "critical"
        elif "high" in response_lower:
            return "high"
        elif "medium" in response_lower:
            return "medium"
        return "low"
    
    def _extract_recommendations(self, response: str) -> List[str]:
        """Extract recommendations from AI response"""
        # Simple extraction - enhance based on your model's output format
        lines = response.split('\n')
        recommendations = []
        for line in lines:
            if 'recommend' in line.lower() or 'action' in line.lower():
                recommendations.append(line.strip())
        return recommendations

class AgenticOS:
    """Main Agentic Operating System with LangGraph orchestration"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.state = AgentState()
        self.log_analyzer = LogAnalyzer(config.get('log_directories', []))
        self.notification_manager = NotificationManager()
        self.ollama_agent = OllamaAgent(config.get('model_name', 'llama2'))
        self.running = False
        self.scheduler_thread = None
        
        # Initialize LangGraph
        self.graph = self._create_langgraph()
        
        # Load scheduled tasks
        self._load_scheduled_tasks()
    
    def _create_langgraph(self) -> StateGraph:
        """Create the LangGraph workflow for log analysis"""
        
        def collect_logs(state: AgentState) -> AgentState:
            """Node: Collect logs from all monitored directories"""
            logger.info("Collecting logs...")
            all_entries = []
            
            for log_dir in self.log_analyzer.log_directories:
                if os.path.exists(log_dir):
                    for log_file in Path(log_dir).glob("*.log"):
                        entries = self.log_analyzer.parse_log_file(str(log_file))
                        all_entries.extend(entries)
            
            state.logs = all_entries
            logger.info(f"Collected {len(all_entries)} log entries")
            return state
        
        def analyze_patterns(state: AgentState) -> AgentState:
            """Node: Analyze log patterns"""
            logger.info("Analyzing log patterns...")
            analysis = self.log_analyzer.analyze_patterns(state.logs)
            state.analysis_results = analysis
            return state
        
        async def ai_analysis(state: AgentState) -> AgentState:
            """Node: Perform AI analysis using Ollama"""
            logger.info("Performing AI analysis...")
            ai_results = await self.ollama_agent.analyze_logs_with_ai(state.analysis_results)
            state.analysis_results.update(ai_results)
            return state
        
        def generate_alerts(state: AgentState) -> AgentState:
            """Node: Generate alerts based on analysis"""
            logger.info("Generating alerts...")
            new_alerts = []
            
            # Generate alerts based on patterns
            patterns = state.analysis_results.get('patterns_found', {})
            
            if 'error' in patterns and len(patterns['error']) > 5:
                alert = Alert(
                    id=f"error_spike_{datetime.now().timestamp()}",
                    level=AlertLevel.HIGH,
                    message=f"High error rate detected: {len(patterns['error'])} errors found",
                    timestamp=datetime.now(),
                    source="pattern_analyzer"
                )
                new_alerts.append(alert)
            
            if 'security' in patterns:
                alert = Alert(
                    id=f"security_alert_{datetime.now().timestamp()}",
                    level=AlertLevel.CRITICAL,
                    message=f"Security-related events detected: {len(patterns['security'])} incidents",
                    timestamp=datetime.now(),
                    source="security_monitor"
                )
                new_alerts.append(alert)
            
            # AI-based alerts
            risk_level = state.analysis_results.get('risk_level', 'low')
            if risk_level in ['high', 'critical']:
                alert = Alert(
                    id=f"ai_alert_{datetime.now().timestamp()}",
                    level=AlertLevel.HIGH if risk_level == 'high' else AlertLevel.CRITICAL,
                    message=f"AI detected {risk_level} risk level in system logs",
                    timestamp=datetime.now(),
                    source="ai_analyzer"
                )
                new_alerts.append(alert)
            
            state.alerts.extend(new_alerts)
            return state
        
        def send_notifications(state: AgentState) -> AgentState:
            """Node: Send notifications for new alerts"""
            logger.info("Sending notifications...")
            
            for alert in state.alerts:
                if not alert.resolved:
                    self.notification_manager.send_notification(
                        title=f"AgenticOS Alert - {alert.level.value.upper()}",
                        message=alert.message,
                        level=alert.level
                    )
            
            return state
        
        # Create the graph
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("collect_logs", collect_logs)
        workflow.add_node("analyze_patterns", analyze_patterns)
        workflow.add_node("ai_analysis", ai_analysis)
        workflow.add_node("generate_alerts", generate_alerts)
        workflow.add_node("send_notifications", send_notifications)
        
        # Define the flow
        workflow.set_entry_point("collect_logs")
        workflow.add_edge("collect_logs", "analyze_patterns")
        workflow.add_edge("analyze_patterns", "ai_analysis")
        workflow.add_edge("ai_analysis", "generate_alerts")
        workflow.add_edge("generate_alerts", "send_notifications")
        
        # Compile the graph
        return workflow.compile(checkpointer=MemorySaver())
    
    def _load_scheduled_tasks(self):
        """Load scheduled tasks from configuration"""
        default_tasks = [
            ScheduledTask(
                id="log_analysis",
                name="Regular Log Analysis",
                action="analyze_logs",
                schedule_pattern="*/5 * * * *"  # Every 5 minutes
            ),
            ScheduledTask(
                id="system_health_check",
                name="System Health Check",
                action="health_check",
                schedule_pattern="0 */1 * * *"  # Every hour
            ),
            ScheduledTask(
                id="cleanup_old_logs",
                name="Cleanup Old Logs",
                action="cleanup_logs",
                schedule_pattern="0 2 * * *"  # Daily at 2 AM
            )
        ]
        
        self.state.tasks = default_tasks
        self._schedule_tasks()
    
    def _schedule_tasks(self):
        """Set up scheduled tasks using the schedule library"""
        schedule.clear()  # Clear existing schedules
        
        for task in self.state.tasks:
            if task.enabled:
                if task.action == "analyze_logs":
                    schedule.every(5).minutes.do(self._run_log_analysis)
                elif task.action == "health_check":
                    schedule.every().hour.do(self._run_health_check)
                elif task.action == "cleanup_logs":
                    schedule.every().day.at("02:00").do(self._cleanup_old_logs)
    
    async def _run_log_analysis(self):
        """Execute the main log analysis workflow"""
        try:
            logger.info("Starting scheduled log analysis...")
            
            # Run the LangGraph workflow
            config = {"configurable": {"thread_id": f"analysis_{datetime.now().timestamp()}"}}
            result = await self.graph.ainvoke(self.state, config)
            
            # Update state
            self.state = result
            
            logger.info("Log analysis completed successfully")
            
        except Exception as e:
            logger.error(f"Log analysis failed: {e}")
            self.notification_manager.send_notification(
                "AgenticOS Error",
                f"Log analysis failed: {str(e)}",
                AlertLevel.HIGH
            )
    
    def _run_health_check(self):
        """Perform system health check"""
        try:
            logger.info("Performing system health check...")
            
            # Check disk usage
            disk_usage = self._check_disk_usage()
            
            # Check memory usage
            memory_usage = self._check_memory_usage()
            
            # Check log file sizes
            log_sizes = self._check_log_file_sizes()
            
            health_data = {
                'disk_usage': disk_usage,
                'memory_usage': memory_usage,
                'log_sizes': log_sizes,
                'timestamp': datetime.now()
            }
            
            self.state.system_status.update(health_data)
            
            # Generate alerts if necessary
            if disk_usage > 90:
                alert = Alert(
                    id=f"disk_alert_{datetime.now().timestamp()}",
                    level=AlertLevel.CRITICAL,
                    message=f"Disk usage critical: {disk_usage}%",
                    timestamp=datetime.now(),
                    source="health_monitor"
                )
                self.state.alerts.append(alert)
                self.notification_manager.send_notification(
                    "Disk Space Critical",
                    f"Disk usage at {disk_usage}%",
                    AlertLevel.CRITICAL
                )
            
            logger.info("Health check completed")
            
        except Exception as e:
            logger.error(f"Health check failed: {e}")
    
    def _check_disk_usage(self) -> float:
        """Check disk usage percentage"""
        try:
            import shutil
            total, used, free = shutil.disk_usage("/")
            return (used / total) * 100
        except:
            return 0.0
    
    def _check_memory_usage(self) -> float:
        """Check memory usage percentage"""
        try:
            import psutil
            return psutil.virtual_memory().percent
        except ImportError:
            # Fallback if psutil not available
            return 0.0
    
    def _check_log_file_sizes(self) -> Dict[str, int]:
        """Check sizes of log files"""
        sizes = {}
        for log_dir in self.log_analyzer.log_directories:
            if os.path.exists(log_dir):
                for log_file in Path(log_dir).glob("*.log"):
                    sizes[str(log_file)] = log_file.stat().st_size
        return sizes
    
    def _cleanup_old_logs(self):
        """Clean up old log files"""
        try:
            logger.info("Starting log cleanup...")
            cutoff_date = datetime.now() - timedelta(days=30)  # Keep 30 days
            
            cleaned_files = 0
            for log_dir in self.log_analyzer.log_directories:
                if os.path.exists(log_dir):
                    for log_file in Path(log_dir).glob("*.log.*"):  # Rotated logs
                        if datetime.fromtimestamp(log_file.stat().st_mtime) < cutoff_date:
                            log_file.unlink()
                            cleaned_files += 1
            
            if cleaned_files > 0:
                self.notification_manager.send_notification(
                    "Log Cleanup",
                    f"Cleaned up {cleaned_files} old log files",
                    AlertLevel.LOW
                )
            
            logger.info(f"Log cleanup completed: {cleaned_files} files removed")
            
        except Exception as e:
            logger.error(f"Log cleanup failed: {e}")
    
    def _scheduler_worker(self):
        """Background worker for scheduled tasks"""
        while self.running:
            schedule.run_pending()
            time.sleep(1)
    
    def start(self):
        """Start the Agentic OS"""
        logger.info("Starting AgenticOS Log Analyzer...")
        self.running = True
        
        # Start scheduler in background thread
        self.scheduler_thread = threading.Thread(target=self._scheduler_worker, daemon=True)
        self.scheduler_thread.start()
        
        # Send startup notification
        self.notification_manager.send_notification(
            "AgenticOS Started",
            "Log analyzer is now monitoring your system",
            AlertLevel.LOW
        )
        
        logger.info("AgenticOS is running...")
    
    def stop(self):
        """Stop the Agentic OS"""
        logger.info("Stopping AgenticOS...")
        self.running = False
        if self.scheduler_thread:
            self.scheduler_thread.join(timeout=5)
        
        self.notification_manager.send_notification(
            "AgenticOS Stopped",
            "Log analyzer has been stopped",
            AlertLevel.LOW
        )
    
    def get_status(self) -> Dict[str, Any]:
        """Get current system status"""
        return {
            'running': self.running,
            'total_logs': len(self.state.logs),
            'active_alerts': len([a for a in self.state.alerts if not a.resolved]),
            'scheduled_tasks': len(self.state.tasks),
            'system_status': self.state.system_status,
            'last_analysis': self.state.analysis_results
        }
    
    def add_custom_task(self, task: ScheduledTask):
        """Add a custom scheduled task"""
        self.state.tasks.append(task)
        self._schedule_tasks()
        logger.info(f"Added custom task: {task.name}")

# Configuration and usage example
def main():
    """Main function to run the Agentic OS"""
    
    # Configuration
    config = {
        'log_directories': [
            '/var/log',           # Linux system logs
            '/tmp/logs',          # Application logs
            './logs',             # Local logs
            # Add your specific log directories
        ],
        'model_name': 'llama2',   # Ollama model to use
        'notification_enabled': True,
        'analysis_interval': 300,  # 5 minutes
    }
    
    # Create and start the Agentic OS
    agentic_os = AgenticOS(config)
    
    try:
        # Start the system
        agentic_os.start()
        
        # Keep the main thread alive
        while True:
            try:
                # Print status every minute
                time.sleep(60)
                status = agentic_os.get_status()
                logger.info(f"System Status: {status}")
                
            except KeyboardInterrupt:
                logger.info("Received interrupt signal")
                break
                
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        
    finally:
        agentic_os.stop()

# Additional utility functions for enhanced functionality
class LogFilter:
    """Advanced log filtering capabilities"""
    
    @staticmethod
    def filter_by_time_range(logs: List[LogEntry], start: datetime, end: datetime) -> List[LogEntry]:
        return [log for log in logs if start <= log.timestamp <= end]
    
    @staticmethod
    def filter_by_level(logs: List[LogEntry], levels: List[str]) -> List[LogEntry]:
        return [log for log in logs if log.level in levels]
    
    @staticmethod
    def filter_by_source(logs: List[LogEntry], sources: List[str]) -> List[LogEntry]:
        return [log for log in logs if any(source in log.source for source in sources)]

class MetricsCollector:
    """Collect and track system metrics"""
    
    def __init__(self):
        self.metrics = {}
    
    def record_metric(self, name: str, value: float, timestamp: datetime = None):
        if timestamp is None:
            timestamp = datetime.now()
        
        if name not in self.metrics:
            self.metrics[name] = []
        
        self.metrics[name].append({
            'value': value,
            'timestamp': timestamp
        })
        
        # Keep only last 1000 entries per metric
        if len(self.metrics[name]) > 1000:
            self.metrics[name] = self.metrics[name][-1000:]
    
    def get_metric_summary(self, name: str, duration_hours: int = 24) -> Dict[str, float]:
        if name not in self.metrics:
            return {}
        
        cutoff = datetime.now() - timedelta(hours=duration_hours)
        recent_values = [
            m['value'] for m in self.metrics[name] 
            if m['timestamp'] >= cutoff
        ]
        
        if not recent_values:
            return {}
        
        return {
            'count': len(recent_values),
            'avg': sum(recent_values) / len(recent_values),
            'min': min(recent_values),
            'max': max(recent_values)
        }

if __name__ == "__main__":
    main()