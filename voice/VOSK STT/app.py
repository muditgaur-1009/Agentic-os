import json
import pyaudio
import vosk
import subprocess
import time
import threading
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import pynput
from pynput.keyboard import Key, Controller
import os
import sys

class VoskSpeechToNotepad:
    def __init__(self):
        # Audio configuration
        self.CHUNK = 1024
        self.FORMAT = pyaudio.paInt16
        self.CHANNELS = 1
        self.RATE = 16000
        
        # Initialize components
        self.model = None
        self.recognizer = None
        self.microphone = None
        self.audio_stream = None
        self.keyboard = Controller()
        
        # State management
        self.is_listening = False
        self.notepad_process = None
        
        # GUI
        self.root = None
        self.setup_gui()
        
        # Try to load model
        self.load_model()
    
    def setup_gui(self):
        """Setup the GUI interface"""
        self.root = tk.Tk()
        self.root.title("Vosk Speech-to-Notepad")
        self.root.geometry("600x500")
        
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(3, weight=1)
        
        # Title
        title_label = ttk.Label(main_frame, text="Vosk Speech-to-Text for Notepad", 
                               font=("Arial", 16, "bold"))
        title_label.grid(row=0, column=0, pady=(0, 20))
        
        # Model status
        self.model_status_var = tk.StringVar(value="Loading model...")
        model_status_label = ttk.Label(main_frame, textvariable=self.model_status_var, 
                                     font=("Arial", 10))
        model_status_label.grid(row=1, column=0, pady=(0, 10))
        
        # Control buttons frame
        control_frame = ttk.Frame(main_frame)
        control_frame.grid(row=2, column=0, pady=(0, 20))
        
        # Buttons
        self.start_button = ttk.Button(control_frame, text="Start Notepad & Listening", 
                                     command=self.start_listening, state=tk.DISABLED)
        self.start_button.pack(side=tk.LEFT, padx=(0, 10))
        
        self.stop_button = ttk.Button(control_frame, text="Stop Listening", 
                                    command=self.stop_listening, state=tk.DISABLED)
        self.stop_button.pack(side=tk.LEFT, padx=(0, 10))
        
        self.notepad_button = ttk.Button(control_frame, text="Open Notepad Only", 
                                       command=self.open_notepad)
        self.notepad_button.pack(side=tk.LEFT)
        
        # Status and recognition display
        display_frame = ttk.LabelFrame(main_frame, text="Recognition Status & Text", padding="10")
        display_frame.grid(row=3, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))
        display_frame.columnconfigure(0, weight=1)
        display_frame.rowconfigure(1, weight=1)
        
        # Status
        self.status_var = tk.StringVar(value="Ready to start")
        status_label = ttk.Label(display_frame, textvariable=self.status_var, 
                               font=("Arial", 10, "bold"))
        status_label.grid(row=0, column=0, sticky=tk.W, pady=(0, 10))
        
        # Recognition text display
        self.text_display = scrolledtext.ScrolledText(display_frame, height=15, wrap=tk.WORD)
        self.text_display.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Instructions
        instructions = """
Instructions:
1. Click 'Start Notepad & Listening' to open Notepad and begin speech recognition
2. Speak clearly into your microphone
3. The recognized text will appear both here and be typed into Notepad
4. Click 'Stop Listening' when done
5. Make sure Notepad window is active/focused for typing to work

Tip: Place this window and Notepad side by side for best experience.
        """
        
        instructions_label = ttk.Label(main_frame, text=instructions, 
                                     font=("Arial", 9), justify=tk.LEFT)
        instructions_label.grid(row=4, column=0, pady=(10, 0), sticky=tk.W)
    
    def load_model(self):
        """Load the Vosk model"""
        def load_in_thread():
            try:
                # Try to find model in common locations
                model_paths = [
                    "vosk-model-en-us-0.22-lgraph",  # Current directory
                    "models/vosk-model-en-us-0.22",  # models subdirectory
                    os.path.expanduser("~/vosk-model-en-us-0.22"),  # Home directory
                ]
                
                model_path = None
                for path in model_paths:
                    if os.path.exists(path):
                        model_path = path
                        break
                
                if not model_path:
                    # Model not found, show instructions
                    self.root.after(0, self.show_model_download_instructions)
                    return
                
                # Load model
                self.model = vosk.Model(model_path)
                self.recognizer = vosk.KaldiRecognizer(self.model, self.RATE)
                
                # Initialize microphone
                self.microphone = pyaudio.PyAudio()
                
                # Update GUI
                self.root.after(0, lambda: self.model_status_var.set("Model loaded successfully!"))
                self.root.after(0, lambda: self.start_button.config(state=tk.NORMAL))
                self.root.after(0, lambda: self.status_var.set("Ready - Click 'Start Notepad & Listening'"))
                
            except Exception as e:
                error_msg = f"Error loading model: {str(e)}"
                self.root.after(0, lambda: self.model_status_var.set(error_msg))
                self.root.after(0, lambda: self.status_var.set("Model loading failed"))
                self.root.after(0, self.show_model_download_instructions)
        
        # Load model in separate thread to avoid blocking GUI
        threading.Thread(target=load_in_thread, daemon=True).start()
    
    def show_model_download_instructions(self):
        """Show instructions for downloading the Vosk model"""
        instructions = """Vosk Model Required!

To use this application, you need to download a Vosk model:

1. Download the English model from:
   https://alphacephei.com/vosk/models

2. Recommended model: vosk-model-en-us-0.22 (40MB)
   Direct link: https://alphacephei.com/vosk/models/vosk-model-en-us-0.22.zip

3. Extract the zip file to the same directory as this script
   OR to a 'models' subdirectory
   OR to your home directory

4. The extracted folder should be named 'vosk-model-en-us-0.22'

5. Restart this application after downloading

Alternative: Install via pip (automatic download):
pip install vosk-models-en-us-0.22
"""
        
        messagebox.showinfo("Download Required", instructions)
    
    def open_notepad(self):
        """Open Notepad application"""
        try:
            if self.notepad_process is None or self.notepad_process.poll() is not None:
                self.notepad_process = subprocess.Popen(['notepad.exe'])
                time.sleep(2)  # Give Notepad time to start
                self.status_var.set("Notepad opened")
            else:
                self.status_var.set("Notepad already running")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to open Notepad: {e}")
    
    def start_listening(self):
        """Start speech recognition and notepad"""
        if self.model is None:
            messagebox.showerror("Error", "Vosk model not loaded!")
            return
        
        try:
            # Open Notepad
            self.open_notepad()
            
            # Start audio stream
            self.audio_stream = self.microphone.open(
                format=self.FORMAT,
                channels=self.CHANNELS,
                rate=self.RATE,
                input=True,
                frames_per_buffer=self.CHUNK
            )
            
            # Update state
            self.is_listening = True
            self.start_button.config(state=tk.DISABLED)
            self.stop_button.config(state=tk.NORMAL)
            self.status_var.set("Listening... Speak into your microphone")
            
            # Start recognition thread
            recognition_thread = threading.Thread(target=self.recognition_loop, daemon=True)
            recognition_thread.start()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start listening: {e}")
            self.stop_listening()
    
    def stop_listening(self):
        """Stop speech recognition"""
        self.is_listening = False
        
        if self.audio_stream:
            self.audio_stream.stop_stream()
            self.audio_stream.close()
            self.audio_stream = None
        
        # Update GUI
        self.start_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)
        self.status_var.set("Stopped listening")
    
    def recognition_loop(self):
        """Main recognition loop (runs in separate thread)"""
        while self.is_listening:
            try:
                # Read audio data
                data = self.audio_stream.read(self.CHUNK, exception_on_overflow=False)
                
                # Process with Vosk
                if self.recognizer.AcceptWaveform(data):
                    # Complete phrase recognized
                    result = json.loads(self.recognizer.Result())
                    text = result.get('text', '')
                    
                    if text:
                        # Add period and capitalize first letter for sentences
                        formatted_text = text.strip()
                        if formatted_text:
                            formatted_text = formatted_text[0].upper() + formatted_text[1:] + '. '
                            
                            # Update GUI (must be done in main thread)
                            self.root.after(0, lambda t=formatted_text: self.process_recognized_text(t))
                
                else:
                    # Partial recognition (ongoing speech)
                    partial_result = json.loads(self.recognizer.PartialResult())
                    partial_text = partial_result.get('partial', '')
                    
                    if partial_text:
                        # Update status with partial text
                        self.root.after(0, lambda t=partial_text: 
                                      self.status_var.set(f"Listening... Current: {t}"))
            
            except Exception as e:
                print(f"Recognition error: {e}")
                time.sleep(0.1)  # Brief pause on error
    
    def process_recognized_text(self, text):
        """Process recognized text (runs in main thread)"""
        try:
            # Add to display
            self.text_display.insert(tk.END, text)
            self.text_display.see(tk.END)
            
            # Type into Notepad
            self.type_to_notepad(text)
            
            # Update status
            self.status_var.set(f"Typed: {text.strip()}")
            
        except Exception as e:
            print(f"Error processing text: {e}")
    
    def type_to_notepad(self, text):
        """Type text into the active window (should be Notepad)"""
        try:
            # Small delay to ensure proper timing
            time.sleep(0.1)
            
            # Type the text
            self.keyboard.type(text)
            
        except Exception as e:
            print(f"Typing error: {e}")
    
    def on_closing(self):
        """Handle window closing"""
        self.stop_listening()
        
        if self.microphone:
            self.microphone.terminate()
        
        if self.notepad_process and self.notepad_process.poll() is None:
            # Ask if user wants to close Notepad too
            if messagebox.askyesno("Close Notepad", "Do you want to close Notepad as well?"):
                self.notepad_process.terminate()
        
        self.root.destroy()
    
    def run(self):
        """Run the application"""
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.root.mainloop()

def main():
    """Main function with error handling"""
    try:
        app = VoskSpeechToNotepad()
        app.run()
    except Exception as e:
        print(f"Application error: {e}")
        messagebox.showerror("Error", f"Failed to start application: {e}")

if __name__ == "__main__":
    # Check dependencies
    try:
        import pyaudio
        import vosk
        import pynput
    except ImportError as e:
        print(f"Missing dependency: {e}")
        print("\nPlease install required packages:")
        print("pip install vosk pyaudio pynput")
        input("Press Enter to exit...")
        sys.exit(1)
    
    main()