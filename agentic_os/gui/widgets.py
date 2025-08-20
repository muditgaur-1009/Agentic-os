"""
GUI Widgets Module

This module provides custom widgets for the Agentic Network Helper GUI,
including console output, status display, control panels, and settings.
"""

import tkinter as tk
from tkinter import ttk, messagebox
import threading
import time
from typing import Optional, Dict, Any, List
from datetime import datetime

import customtkinter as ctk
from loguru import logger

from ..utils.config import get_gui_config, get_config


class ConsoleWidget(ctk.CTkFrame):
    """Console output widget with colored text and auto-scroll."""
    
    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)
        self.setup_ui()
        self.message_history = []
        self.max_messages = 1000
    
    def setup_ui(self):
        """Setup the console UI."""
        # Configure grid
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)
        
        # Title
        self.title_label = ctk.CTkLabel(self, text="Console Output", font=ctk.CTkFont(size=14, weight="bold"))
        self.title_label.grid(row=0, column=0, sticky="w", padx=10, pady=(10, 5))
        
        # Console text widget
        self.text_widget = ctk.CTkTextbox(self, wrap="word", font=ctk.CTkFont(size=11))
        self.text_widget.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 10))
        
        # Scrollbar
        self.scrollbar = ctk.CTkScrollbar(self, command=self.text_widget._textbox.yview)
        self.scrollbar.grid(row=1, column=1, sticky="ns", pady=(0, 10))
        self.text_widget._textbox.configure(yscrollcommand=self.scrollbar.set)
        
        # Control buttons frame
        self.button_frame = ctk.CTkFrame(self)
        self.button_frame.grid(row=2, column=0, columnspan=2, sticky="ew", padx=10, pady=(0, 10))
        
        # Clear button
        self.clear_button = ctk.CTkButton(
            self.button_frame, 
            text="Clear", 
            command=self.clear,
            width=80
        )
        self.clear_button.pack(side="left", padx=(0, 10))
        
        # Auto-scroll toggle
        self.auto_scroll_var = tk.BooleanVar(value=True)
        self.auto_scroll_checkbox = ctk.CTkCheckBox(
            self.button_frame,
            text="Auto-scroll",
            variable=self.auto_scroll_var
        )
        self.auto_scroll_checkbox.pack(side="left", padx=(0, 10))
        
        # Word wrap toggle
        self.word_wrap_var = tk.BooleanVar(value=True)
        self.word_wrap_checkbox = ctk.CTkCheckBox(
            self.button_frame,
            text="Word wrap",
            variable=self.word_wrap_var,
            command=self.toggle_word_wrap
        )
        self.word_wrap_checkbox.pack(side="left")
    
    def add_message(self, message: str, message_type: str = "info") -> None:
        """Add a message to the console."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        
        # Color coding based on message type
        colors = {
            "info": "blue",
            "success": "green", 
            "warning": "orange",
            "error": "red",
            "output": "gray"
        }
        
        color = colors.get(message_type, "black")
        formatted_message = f"[{timestamp}] {message}\n"
        
        # Add to history
        self.message_history.append({
            "timestamp": timestamp,
            "message": message,
            "type": message_type
        })
        
        # Limit history size
        if len(self.message_history) > self.max_messages:
            self.message_history = self.message_history[-self.max_messages//2:]
        
        # Add to text widget
        self.text_widget.insert("end", formatted_message)
        
        # Apply color tag
        start_index = f"end-{len(formatted_message)+1}c"
        end_index = "end-1c"
        self.text_widget.tag_add(color, start_index, end_index)
        
        # Auto-scroll if enabled
        if self.auto_scroll_var.get():
            self.text_widget.see("end")
    
    def clear(self) -> None:
        """Clear the console."""
        self.text_widget.delete("1.0", "end")
        self.message_history.clear()
    
    def toggle_word_wrap(self) -> None:
        """Toggle word wrap."""
        if self.word_wrap_var.get():
            self.text_widget.configure(wrap="word")
        else:
            self.text_widget.configure(wrap="none")
    
    def save_to_file(self, filename: str) -> None:
        """Save console output to file."""
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                for entry in self.message_history:
                    f.write(f"[{entry['timestamp']}] {entry['message']}\n")
        except Exception as e:
            logger.error(f"Error saving console to file: {e}")
            raise


class StatusWidget(ctk.CTkFrame):
    """Status display widget showing system information."""
    
    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)
        self.setup_ui()
        self.status_data = {}
    
    def setup_ui(self):
        """Setup the status UI."""
        # Configure grid
        self.grid_columnconfigure(1, weight=1)
        
        # Title
        self.title_label = ctk.CTkLabel(self, text="System Status", font=ctk.CTkFont(size=14, weight="bold"))
        self.title_label.grid(row=0, column=0, columnspan=2, sticky="w", padx=10, pady=(10, 5))
        
        # Status indicators
        self.status_frame = ctk.CTkFrame(self)
        self.status_frame.grid(row=1, column=0, columnspan=2, sticky="ew", padx=10, pady=(0, 10))
        
        # Create status labels
        self.status_labels = {}
        status_items = [
            ("os", "OS"),
            ("shell", "Shell"),
            ("admin", "Admin"),
            ("cpu", "CPU"),
            ("memory", "Memory"),
            ("disk", "Disk"),
            ("network", "Network")
        ]
        
        for i, (key, label) in enumerate(status_items):
            # Label
            label_widget = ctk.CTkLabel(self.status_frame, text=f"{label}:", font=ctk.CTkFont(size=11))
            label_widget.grid(row=i//3, column=(i%3)*2, sticky="w", padx=(10, 5), pady=2)
            
            # Value
            value_widget = ctk.CTkLabel(self.status_frame, text="Unknown", font=ctk.CTkFont(size=11))
            value_widget.grid(row=i//3, column=(i%3)*2+1, sticky="w", padx=(0, 20), pady=2)
            
            self.status_labels[key] = value_widget
    
    def update_status(self, status_data: Dict[str, Any]) -> None:
        """Update the status display."""
        self.status_data = status_data
        
        try:
            # Update OS info
            if "os_info" in status_data:
                os_info = status_data["os_info"]
                self.status_labels["os"].configure(text=f"{os_info.get('os_name', 'Unknown')}")
                self.status_labels["shell"].configure(text=os_info.get('shell_type', 'Unknown'))
                self.status_labels["admin"].configure(text="Yes" if os_info.get('is_admin', False) else "No")
            
            # Update system resources
            if "system_resources" in status_data:
                resources = status_data["system_resources"]
                cpu_percent = resources.get("cpu_percent", 0)
                memory_percent = resources.get("memory_percent", 0)
                disk_percent = resources.get("disk_percent", 0)
                
                self.status_labels["cpu"].configure(text=f"{cpu_percent:.1f}%")
                self.status_labels["memory"].configure(text=f"{memory_percent:.1f}%")
                self.status_labels["disk"].configure(text=f"{disk_percent:.1f}%")
            
            # Update network status
            if "network_interfaces" in status_data:
                interfaces = status_data["network_interfaces"]
                if interfaces:
                    self.status_labels["network"].configure(text="Connected")
                else:
                    self.status_labels["network"].configure(text="Disconnected")
                    
        except Exception as e:
            logger.error(f"Error updating status: {e}")


class ControlPanel(ctk.CTkFrame):
    """Control panel for command input and execution."""
    
    def __init__(self, parent, main_window, **kwargs):
        super().__init__(parent, **kwargs)
        self.main_window = main_window
        self.setup_ui()
    
    def setup_ui(self):
        """Setup the control panel UI."""
        # Configure grid
        self.grid_columnconfigure(1, weight=1)
        
        # Title
        self.title_label = ctk.CTkLabel(self, text="Command Control", font=ctk.CTkFont(size=14, weight="bold"))
        self.title_label.grid(row=0, column=0, columnspan=3, sticky="w", padx=10, pady=(10, 5))
        
        # Text input
        self.input_label = ctk.CTkLabel(self, text="Command:")
        self.input_label.grid(row=1, column=0, sticky="w", padx=10, pady=(0, 5))
        
        self.text_input = ctk.CTkEntry(self, placeholder_text="Enter natural language command...")
        self.text_input.grid(row=1, column=1, sticky="ew", padx=(10, 5), pady=(0, 5))
        self.text_input.bind("<Return>", lambda e: self.execute_text_command())
        
        # Execute button
        self.execute_button = ctk.CTkButton(
            self, 
            text="Execute", 
            command=self.execute_text_command,
            width=100
        )
        self.execute_button.grid(row=1, column=2, padx=(5, 10), pady=(0, 5))
        
        # Voice control frame
        self.voice_frame = ctk.CTkFrame(self)
        self.voice_frame.grid(row=2, column=0, columnspan=3, sticky="ew", padx=10, pady=(0, 10))
        
        # Voice button
        self.voice_button = ctk.CTkButton(
            self.voice_frame,
            text="🎤 Start Voice Listening",
            command=self.start_voice_listening,
            width=200
        )
        self.voice_button.pack(side="left", padx=(0, 10))
        
        # Voice status
        self.voice_status = ctk.CTkLabel(self.voice_frame, text="Voice input ready")
        self.voice_status.pack(side="left")
    
    def execute_text_command(self) -> None:
        """Execute the text command."""
        text = self.text_input.get().strip()
        if text:
            self.main_window.execute_text_command(text)
            self.text_input.delete(0, "end")
    
    def start_voice_listening(self) -> None:
        """Start voice listening."""
        self.voice_button.configure(text="🎤 Listening...", state="disabled")
        self.voice_status.configure(text="Listening for voice input...")
        
        def listen():
            try:
                self.main_window.start_voice_listening()
            finally:
                # Reset button state
                self.voice_button.configure(text="🎤 Start Voice Listening", state="normal")
                self.voice_status.configure(text="Voice input ready")
        
        # Run in separate thread
        threading.Thread(target=listen, daemon=True).start()
    
    def paste_text(self) -> None:
        """Paste text from clipboard."""
        try:
            clipboard_text = self.main_window.root.clipboard_get()
            self.text_input.insert("end", clipboard_text)
        except Exception:
            pass


class SettingsPanel(ctk.CTkFrame):
    """Settings panel for configuration options."""
    
    def __init__(self, parent, main_window, **kwargs):
        super().__init__(parent, **kwargs)
        self.main_window = main_window
        self.setup_ui()
    
    def setup_ui(self):
        """Setup the settings panel UI."""
        # Configure grid
        self.grid_columnconfigure(1, weight=1)
        
        # Collapsible title
        self.title_frame = ctk.CTkFrame(self)
        self.title_frame.grid(row=0, column=0, columnspan=2, sticky="ew", padx=10, pady=(10, 5))
        
        self.title_label = ctk.CTkLabel(
            self.title_frame, 
            text="⚙️ Settings", 
            font=ctk.CTkFont(size=14, weight="bold")
        )
        self.title_label.pack(side="left", padx=10, pady=5)
        
        self.toggle_button = ctk.CTkButton(
            self.title_frame,
            text="▼",
            width=30,
            command=self.toggle_panel
        )
        self.toggle_button.pack(side="right", padx=10, pady=5)
        
        # Settings content (initially hidden)
        self.settings_frame = ctk.CTkFrame(self)
        self.settings_frame.grid(row=1, column=0, columnspan=2, sticky="ew", padx=10, pady=(0, 10))
        self.settings_frame.grid_remove()  # Initially hidden
        
        self.setup_settings_content()
        self.panel_expanded = False
    
    def setup_settings_content(self):
        """Setup the settings content."""
        # STT Engine selection
        self.stt_label = ctk.CTkLabel(self.settings_frame, text="Speech-to-Text Engine:")
        self.stt_label.grid(row=0, column=0, sticky="w", padx=10, pady=(10, 5))
        
        self.stt_var = tk.StringVar(value="whisper")
        self.stt_combo = ctk.CTkComboBox(
            self.settings_frame,
            values=["whisper", "google"],
            variable=self.stt_var
        )
        self.stt_combo.grid(row=0, column=1, sticky="ew", padx=(10, 10), pady=(10, 5))
        
        # LLM Provider selection
        self.llm_label = ctk.CTkLabel(self.settings_frame, text="LLM Provider:")
        self.llm_label.grid(row=1, column=0, sticky="w", padx=10, pady=(0, 5))
        
        self.llm_var = tk.StringVar(value="ollama")
        self.llm_combo = ctk.CTkComboBox(
            self.settings_frame,
            values=["ollama", "openai"],
            variable=self.llm_var
        )
        self.llm_combo.grid(row=1, column=1, sticky="ew", padx=(10, 10), pady=(0, 5))
        
        # Safety settings
        self.safety_label = ctk.CTkLabel(self.settings_frame, text="Safety Settings:")
        self.safety_label.grid(row=2, column=0, sticky="w", padx=10, pady=(10, 5))
        
        self.confirmation_var = tk.BooleanVar(value=True)
        self.confirmation_checkbox = ctk.CTkCheckBox(
            self.settings_frame,
            text="Require confirmation for risky commands",
            variable=self.confirmation_var
        )
        self.confirmation_checkbox.grid(row=2, column=1, sticky="w", padx=(10, 10), pady=(10, 5))
        
        # Apply button
        self.apply_button = ctk.CTkButton(
            self.settings_frame,
            text="Apply Settings",
            command=self.apply_settings,
            width=120
        )
        self.apply_button.grid(row=3, column=0, columnspan=2, pady=(10, 10))
    
    def toggle_panel(self):
        """Toggle the settings panel visibility."""
        if self.panel_expanded:
            self.settings_frame.grid_remove()
            self.toggle_button.configure(text="▼")
            self.panel_expanded = False
        else:
            self.settings_frame.grid()
            self.toggle_button.configure(text="▲")
            self.panel_expanded = True
    
    def apply_settings(self):
        """Apply the current settings."""
        try:
            # Apply STT engine change
            if self.main_window.agentic_helper:
                self.main_window.agentic_helper.switch_stt_engine(self.stt_var.get())
            
            # Apply LLM provider change
            if self.main_window.agentic_helper:
                self.main_window.agentic_helper.switch_llm_provider(self.llm_var.get())
            
            # Apply safety settings
            config = get_config()
            config.safety.require_confirmation = self.confirmation_var.get()
            config.save_config()
            
            messagebox.showinfo("Success", "Settings applied successfully")
            
        except Exception as e:
            logger.error(f"Error applying settings: {e}")
            messagebox.showerror("Error", f"Failed to apply settings: {str(e)}")
