"""
Main GUI Window Module

This module provides the main application window for the Agentic Network Helper
with a modern, user-friendly interface using customtkinter.
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import threading
import time
from typing import Optional, Dict, Any
from pathlib import Path

import customtkinter as ctk
from loguru import logger

from ..core import AgenticHelper, AgenticResult
from ..utils.config import get_gui_config, get_config
from ..utils.logger import get_structured_logger
from .widgets import ConsoleWidget, StatusWidget, ControlPanel, SettingsPanel


class MainWindow:
    """
    Main application window for the Agentic Network Helper.
    
    Provides a modern GUI interface with real-time console output,
    status monitoring, and control panels.
    """
    
    def __init__(self):
        """Initialize the main window."""
        self.config = get_gui_config()
        self.logger = get_structured_logger()
        
        # Initialize the main window
        self.setup_window()
        
        # Initialize Agentic Helper
        self.agentic_helper = None
        self.init_agentic_helper()
        
        # Setup UI components
        self.setup_ui()
        
        # Setup event handlers
        self.setup_events()
        
        # Start status updates
        self.start_status_updates()
        
        logger.info("Main window initialized successfully")
    
    def setup_window(self):
        """Setup the main window properties."""
        # Set appearance mode and color theme
        ctk.set_appearance_mode(self.config.theme)
        ctk.set_default_color_theme("blue")
        
        # Create main window
        self.root = ctk.CTk()
        self.root.title("Agentic OS Helper")
        self.root.geometry(self.config.window_size)
        self.root.minsize(800, 600)
        
        # Configure grid weights
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(1, weight=1)
        
        # Handle window close
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
    
    def init_agentic_helper(self):
        """Initialize the Agentic Helper."""
        try:
            self.agentic_helper = AgenticHelper()
            self.logger.log_system_event("gui_started", {"status": "success"})
        except Exception as e:
            logger.error(f"Failed to initialize Agentic Helper: {e}")
            messagebox.showerror("Initialization Error", 
                               f"Failed to initialize Agentic Helper:\n{str(e)}")
            self.agentic_helper = None
    
    def setup_ui(self):
        """Setup the user interface components."""
        # Create main frame
        self.main_frame = ctk.CTkFrame(self.root)
        self.main_frame.grid(row=0, column=0, columnspan=2, sticky="nsew", padx=10, pady=10)
        self.main_frame.grid_rowconfigure(1, weight=1)
        self.main_frame.grid_columnconfigure(0, weight=1)
        
        # Title
        self.title_label = ctk.CTkLabel(
            self.main_frame, 
            text="Agentic OS Helper", 
            font=ctk.CTkFont(size=24, weight="bold")
        )
        self.title_label.grid(row=0, column=0, pady=(10, 20))
        
        # Control panel
        self.control_panel = ControlPanel(self.main_frame, self)
        self.control_panel.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 10))
        
        # Console widget
        self.console_widget = ConsoleWidget(self.main_frame)
        self.console_widget.grid(row=2, column=0, sticky="nsew", padx=10, pady=(0, 10))
        
        # Status widget
        self.status_widget = StatusWidget(self.main_frame)
        self.status_widget.grid(row=3, column=0, sticky="ew", padx=10, pady=(0, 10))
        
        # Settings panel (collapsible)
        self.settings_panel = SettingsPanel(self.main_frame, self)
        self.settings_panel.grid(row=4, column=0, sticky="ew", padx=10, pady=(0, 10))
        
        # Menu bar
        self.setup_menu()
    
    def setup_menu(self):
        """Setup the menu bar."""
        self.menu_bar = tk.Menu(self.root)
        self.root.config(menu=self.menu_bar)
        
        # File menu
        file_menu = tk.Menu(self.menu_bar, tearoff=0)
        self.menu_bar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="New Session", command=self.new_session)
        file_menu.add_command(label="Save Log", command=self.save_log)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.on_closing)
        
        # Tools menu
        tools_menu = tk.Menu(self.menu_bar, tearoff=0)
        self.menu_bar.add_cascade(label="Tools", menu=tools_menu)
        tools_menu.add_command(label="System Status", command=self.show_system_status)
        tools_menu.add_command(label="Configuration", command=self.show_configuration)
        tools_menu.add_command(label="Session Summary", command=self.show_session_summary)
        
        # Help menu
        help_menu = tk.Menu(self.menu_bar, tearoff=0)
        self.menu_bar.add_cascade(label="Help", menu=help_menu)
        help_menu.add_command(label="About", command=self.show_about)
        help_menu.add_command(label="Documentation", command=self.show_documentation)
    
    def setup_events(self):
        """Setup event handlers."""
        # Bind keyboard shortcuts
        self.root.bind("<Control-Return>", lambda e: self.control_panel.execute_text_command())
        self.root.bind("<Control-v>", lambda e: self.control_panel.paste_text())
        self.root.bind("<F5>", lambda e: self.refresh_status())
    
    def start_status_updates(self):
        """Start periodic status updates."""
        def update_status():
            while True:
                try:
                    if self.agentic_helper:
                        self.status_widget.update_status(self.agentic_helper.get_system_status())
                    time.sleep(5)  # Update every 5 seconds
                except Exception as e:
                    logger.error(f"Error updating status: {e}")
                    break
        
        self.status_thread = threading.Thread(target=update_status, daemon=True)
        self.status_thread.start()
    
    def execute_text_command(self, text: str) -> None:
        """Execute a text command."""
        if not self.agentic_helper:
            messagebox.showerror("Error", "Agentic Helper not initialized")
            return
        
        def execute():
            try:
                self.console_widget.add_message(f"Executing: {text}", "info")
                result = self.agentic_helper.process_text_input(text)
                
                if result.success:
                    self.console_widget.add_message(f"Command executed successfully", "success")
                    self.console_widget.add_message(f"Output: {result.execution_result.stdout}", "output")
                else:
                    self.console_widget.add_message(f"Command failed: {result.error_message}", "error")
                    if result.execution_result.stderr:
                        self.console_widget.add_message(f"Error: {result.execution_result.stderr}", "error")
                
            except Exception as e:
                logger.error(f"Error executing command: {e}")
                self.console_widget.add_message(f"Error: {str(e)}", "error")
        
        # Run in separate thread to avoid blocking UI
        threading.Thread(target=execute, daemon=True).start()
    
    def start_voice_listening(self) -> None:
        """Start voice listening mode."""
        if not self.agentic_helper:
            messagebox.showerror("Error", "Agentic Helper not initialized")
            return
        
        def listen():
            try:
                self.console_widget.add_message("Listening for voice input...", "info")
                result = self.agentic_helper.listen_and_execute()
                
                if result.success:
                    self.console_widget.add_message(f"Voice command executed: {result.generated_command}", "success")
                    self.console_widget.add_message(f"Output: {result.execution_result.stdout}", "output")
                else:
                    self.console_widget.add_message(f"Voice command failed: {result.error_message}", "error")
                
            except Exception as e:
                logger.error(f"Error in voice listening: {e}")
                self.console_widget.add_message(f"Error: {str(e)}", "error")
        
        # Run in separate thread
        threading.Thread(target=listen, daemon=True).start()
    
    def new_session(self) -> None:
        """Start a new session."""
        if self.agentic_helper:
            self.agentic_helper.clear_session()
            self.console_widget.clear()
            self.console_widget.add_message("New session started", "info")
            logger.info("New session started")
    
    def save_log(self) -> None:
        """Save the current log."""
        try:
            filename = filedialog.asksaveasfilename(
                defaultextension=".txt",
                filetypes=[("Text files", "*.txt"), ("All files", "*.*")]
            )
            if filename:
                self.console_widget.save_to_file(filename)
                messagebox.showinfo("Success", f"Log saved to {filename}")
        except Exception as e:
            logger.error(f"Error saving log: {e}")
            messagebox.showerror("Error", f"Failed to save log: {str(e)}")
    
    def show_system_status(self) -> None:
        """Show system status dialog."""
        if not self.agentic_helper:
            messagebox.showerror("Error", "Agentic Helper not initialized")
            return
        
        try:
            status = self.agentic_helper.get_system_status()
            
            # Create status window
            status_window = ctk.CTkToplevel(self.root)
            status_window.title("System Status")
            status_window.geometry("600x400")
            
            # Create text widget to display status
            text_widget = ctk.CTkTextbox(status_window)
            text_widget.pack(fill="both", expand=True, padx=10, pady=10)
            
            # Format and display status
            import json
            formatted_status = json.dumps(status, indent=2)
            text_widget.insert("1.0", formatted_status)
            text_widget.configure(state="disabled")
            
        except Exception as e:
            logger.error(f"Error showing system status: {e}")
            messagebox.showerror("Error", f"Failed to show system status: {str(e)}")
    
    def show_configuration(self) -> None:
        """Show configuration dialog."""
        try:
            config = get_config()
            config_summary = config.get_config_summary()
            
            # Create config window
            config_window = ctk.CTkToplevel(self.root)
            config_window.title("Configuration")
            config_window.geometry("500x400")
            
            # Create text widget
            text_widget = ctk.CTkTextbox(config_window)
            text_widget.pack(fill="both", expand=True, padx=10, pady=10)
            
            # Format and display config
            import json
            formatted_config = json.dumps(config_summary, indent=2)
            text_widget.insert("1.0", formatted_config)
            text_widget.configure(state="disabled")
            
        except Exception as e:
            logger.error(f"Error showing configuration: {e}")
            messagebox.showerror("Error", f"Failed to show configuration: {str(e)}")
    
    def show_session_summary(self) -> None:
        """Show session summary dialog."""
        if not self.agentic_helper:
            messagebox.showerror("Error", "Agentic Helper not initialized")
            return
        
        try:
            summary = self.agentic_helper.get_session_summary()
            
            # Create summary window
            summary_window = ctk.CTkToplevel(self.root)
            summary_window.title("Session Summary")
            summary_window.geometry("500x300")
            
            # Create text widget
            text_widget = ctk.CTkTextbox(summary_window)
            text_widget.pack(fill="both", expand=True, padx=10, pady=10)
            
            # Format and display summary
            import json
            formatted_summary = json.dumps(summary, indent=2)
            text_widget.insert("1.0", formatted_summary)
            text_widget.configure(state="disabled")
            
        except Exception as e:
            logger.error(f"Error showing session summary: {e}")
            messagebox.showerror("Error", f"Failed to show session summary: {str(e)}")
    
    def show_about(self) -> None:
        """Show about dialog."""
        about_text = """
Agentic OS Helper v1.0.0

A sophisticated Python-based agentic system that converts 
natural language commands to OS-level operations.

Features:
• Speech-to-Text recognition
• AI-powered command generation
• Cross-platform support
• Safety and validation
• Real-time monitoring

Built with Python, customtkinter, and modern AI technologies.
        """
        
        messagebox.showinfo("About", about_text)
    
    def show_documentation(self) -> None:
        """Show documentation."""
        # In a real implementation, this would open documentation
        messagebox.showinfo("Documentation", 
                          "Documentation is available in the docs/ directory.\n"
                          "Please refer to the README.md file for usage instructions.")
    
    def refresh_status(self) -> None:
        """Refresh the status display."""
        if self.agentic_helper:
            self.status_widget.update_status(self.agentic_helper.get_system_status())
    
    def on_closing(self) -> None:
        """Handle window closing."""
        try:
            if self.agentic_helper:
                self.agentic_helper.cleanup()
            self.logger.log_system_event("gui_closed", {"status": "success"})
            self.root.quit()
            self.root.destroy()
        except Exception as e:
            logger.error(f"Error during cleanup: {e}")
            self.root.quit()
            self.root.destroy()
    
    def run(self) -> None:
        """Run the main application."""
        try:
            self.root.mainloop()
        except Exception as e:
            logger.error(f"Error running main window: {e}")
            raise


def main():
    """Main entry point for the GUI application."""
    try:
        app = MainWindow()
        app.run()
    except Exception as e:
        logger.error(f"Failed to start GUI application: {e}")
        messagebox.showerror("Fatal Error", f"Failed to start application:\n{str(e)}")


if __name__ == "__main__":
    main()
