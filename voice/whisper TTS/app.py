import whisper
import pyaudio
import wave
import tempfile
import os
import subprocess
import threading
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
from pynput.keyboard import Controller
import time
import queue
import numpy as np

class WhisperSpeechToNotepad:
    def __init__(self):
        # Audio configuration
        self.CHUNK = 1024
        self.FORMAT = pyaudio.paInt16
        self.CHANNELS = 1
        self.RATE = 16000
        self.RECORD_SECONDS = 3  # Record in 3-second chunks
        
        # Initialize components
        self.whisper_model = None
        self.microphone = None
        self.keyboard = Controller()
        
        # State management
        self.is_listening = False
        self.notepad_process = None
        self.audio_queue = queue.Queue()
        
        # GUI
        self.root = None
        self.setup_gui()
        
        # Load Whisper model
        self.load_model()
    
    def setup_gui(self):
        """Setup the GUI interface"""
        self.root = tk.Tk()
        self.root.title("Whisper Speech-to-Notepad (High Accuracy)")
        self.root.geometry("700x600")
        
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(4, weight=1)
        
        # Title
        title_label = ttk.Label(main_frame, text="Whisper Speech-to-Text for Notepad", 
                               font=("Arial", 16, "bold"))
        title_label.grid(row=0, column=0, pady=(0, 10))
        
        # Model selection frame
        model_frame = ttk.LabelFrame(main_frame, text="Model Settings", padding="10")
        model_frame.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        model_frame.columnconfigure(1, weight=1)
        
        ttk.Label(model_frame, text="Model Size:").grid(row=0, column=0, sticky=tk.W)
        self.model_var = tk.StringVar(value="base")
        model_combo = ttk.Combobox(model_frame, textvariable=self.model_var, 
                                  values=["tiny", "base", "small", "medium", "large"],
                                  state="readonly", width=15)
        model_combo.grid(row=0, column=1, sticky=tk.W, padx=(5, 0))
        
        ttk.Button(model_frame, text="Load Model", 
                  command=self.load_model).grid(row=0, column=2, padx=(10, 0))
        
        # Model info
        model_info = ttk.Label(model_frame, 
                              text="tiny=39MB/fast, base=74MB/good, small=244MB/better, medium=769MB/great, large=1550MB/best",
                              font=("Arial", 8))
        model_info.grid(row=1, column=0, columnspan=3, sticky=tk.W, pady=(5, 0))
        
        # Model status
        self.model_status_var = tk.StringVar(value="Loading model...")
        model_status_label = ttk.Label(main_frame, textvariable=self.model_status_var, 
                                     font=("Arial", 10, "bold"))
        model_status_label.grid(row=2, column=0, pady=(0, 10))
        
        # Control buttons frame
        control_frame = ttk.Frame(main_frame)
        control_frame.grid(row=3, column=0, pady=(0, 15))
        
        # Buttons
        self.start_button = ttk.Button(control_frame, text="Start Notepad & Listening", 
                                     command=self.start_listening, state=tk.DISABLED)
        self.start_button.pack(side=tk.LEFT, padx=(0, 10))
        
        self.stop_button = ttk.Button(control_frame, text="Stop Listening", 
                                    command=self.stop_listening, state=tk.DISABLED)
        self.stop_button.pack(side=tk.LEFT, padx=(0, 10))
        
        self.notepad_button = ttk.Button(control_frame, text="Open Notepad Only", 
                                       command=self.open_notepad)
        self.notepad_button.pack(side=tk.LEFT, padx=(0, 10))
        
        self.test_button = ttk.Button(control_frame, text="Test Audio", 
                                    command=self.test_audio)
        self.test_button.pack(side=tk.LEFT)
        
        # Status and recognition display
        display_frame = ttk.LabelFrame(main_frame, text="Recognition Status & Text", padding="10")
        display_frame.grid(row=4, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        display_frame.columnconfigure(0, weight=1)
        display_frame.rowconfigure(2, weight=1)
        
        # Status
        self.status_var = tk.StringVar(value="Loading...")
        status_label = ttk.Label(display_frame, textvariable=self.status_var, 
                               font=("Arial", 10, "bold"))
        status_label.grid(row=0, column=0, sticky=tk.W, pady=(0, 5))
        
        # Audio level indicator
        self.audio_level_var = tk.StringVar(value="Audio Level: ■□□□□")
        audio_level_label = ttk.Label(display_frame, textvariable=self.audio_level_var, 
                                    font=("Courier", 9))
        audio_level_label.grid(row=1, column=0, sticky=tk.W, pady=(0, 10))
        
        # Recognition text display
        self.text_display = scrolledtext.ScrolledText(display_frame, height=12, wrap=tk.WORD,
                                                     font=("Arial", 10))
        self.text_display.grid(row=2, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Instructions
        instructions = """
🎤 WHISPER SPEECH-TO-TEXT INSTRUCTIONS:

1. Select model size (base recommended for good accuracy/speed balance)
2. Click 'Test Audio' to check microphone
3. Click 'Start Notepad & Listening' to begin
4. Speak clearly - Whisper processes in 3-second chunks
5. Recognition appears here and types into Notepad automatically

💡 TIPS FOR BEST ACCURACY:
• Use 'base' or 'small' model for best balance
• Speak at normal pace with clear pronunciation
• Minimize background noise
• Keep Notepad window focused/active
• Pause briefly between sentences

🔧 MODELS:
• tiny: Fastest, lower accuracy (good for testing)
• base: Recommended - good accuracy & speed
• small/medium/large: Higher accuracy, slower processing
        """
        
        instructions_label = ttk.Label(main_frame, text=instructions, 
                                     font=("Arial", 9), justify=tk.LEFT)
        instructions_label.grid(row=5, column=0, pady=(15, 0), sticky=(tk.W, tk.E))
    
    def load_model(self):
        """Load the Whisper model"""
        def load_in_thread():
            try:
                model_size = self.model_var.get()
                self.root.after(0, lambda: self.model_status_var.set(f"Loading {model_size} model..."))
                self.root.after(0, lambda: self.status_var.set("Loading Whisper model, please wait..."))
                
                # Load Whisper model
                self.whisper_model = whisper.load_model(model_size)
                
                # Initialize microphone
                self.microphone = pyaudio.PyAudio()
                
                # Update GUI
                self.root.after(0, lambda: self.model_status_var.set(f"✅ {model_size.capitalize()} model loaded successfully!"))
                self.root.after(0, lambda: self.start_button.config(state=tk.NORMAL))
                self.root.after(0, lambda: self.test_button.config(state=tk.NORMAL))
                self.root.after(0, lambda: self.status_var.set("Ready! Click 'Start Notepad & Listening' or 'Test Audio'"))
                
            except Exception as e:
                error_msg = f"❌ Error loading model: {str(e)}"
                self.root.after(0, lambda: self.model_status_var.set(error_msg))
                self.root.after(0, lambda: self.status_var.set("Model loading failed"))
                self.root.after(0, lambda: messagebox.showerror("Model Error", 
                    f"Failed to load Whisper model.\n\nError: {e}\n\nTry:\n1. pip install --upgrade openai-whisper\n2. Check internet connection for first-time model download"))
        
        # Disable buttons while loading
        self.start_button.config(state=tk.DISABLED)
        self.test_button.config(state=tk.DISABLED)
        
        # Load model in separate thread
        threading.Thread(target=load_in_thread, daemon=True).start()
    
    def test_audio(self):
        """Test audio input and show levels"""
        if not self.whisper_model:
            messagebox.showerror("Error", "Please load a model first!")
            return
        
        def audio_test():
            try:
                self.root.after(0, lambda: self.status_var.set("Testing audio... Speak now!"))
                
                # Record 3 seconds of audio
                frames = []
                stream = self.microphone.open(format=self.FORMAT,
                                           channels=self.CHANNELS,
                                           rate=self.RATE,
                                           input=True,
                                           frames_per_buffer=self.CHUNK)
                
                for i in range(0, int(self.RATE / self.CHUNK * 3)):
                    data = stream.read(self.CHUNK)
                    frames.append(data)
                    
                    # Show audio level
                    audio_data = np.frombuffer(data, dtype=np.int16)
                    volume = np.sqrt(np.mean(audio_data**2))
                    level = min(5, int(volume / 1000))
                    level_display = "■" * level + "□" * (5 - level)
                    self.root.after(0, lambda l=level_display: self.audio_level_var.set(f"Audio Level: {l}"))
                
                stream.stop_stream()
                stream.close()
                
                # Save and transcribe
                self.root.after(0, lambda: self.status_var.set("Processing audio..."))
                
                # Create and properly close the WAV file
                temp_file_path = None
                try:
                    # Create temporary file
                    temp_fd, temp_file_path = tempfile.mkstemp(suffix=".wav")
                    
                    # Write WAV file using file descriptor
                    with os.fdopen(temp_fd, 'wb') as temp_file:
                        wf = wave.open(temp_file, 'wb')
                        wf.setnchannels(self.CHANNELS)
                        wf.setsampwidth(self.microphone.get_sample_size(self.FORMAT))
                        wf.setframerate(self.RATE)
                        wf.writeframes(b''.join(frames))
                        wf.close()
                    
                    # Transcribe
                    result = self.whisper_model.transcribe(temp_file_path)
                    text = result["text"].strip()
                    
                finally:
                    # Clean up temporary file
                    if temp_file_path and os.path.exists(temp_file_path):
                        try:
                            os.unlink(temp_file_path)
                        except:
                            pass  # Ignore cleanup errors
                
                # Display result
                if text:
                    self.root.after(0, lambda: self.text_display.insert(tk.END, f"🧪 TEST: {text}\n\n"))
                    self.root.after(0, lambda: self.text_display.see(tk.END))
                    self.root.after(0, lambda: self.status_var.set(f"✅ Test successful! Recognized: '{text[:50]}...'"))
                else:
                    self.root.after(0, lambda: self.status_var.set("❌ No speech detected. Try speaking louder or closer to mic."))
                
            except Exception as e:
                self.root.after(0, lambda: self.status_var.set(f"❌ Audio test failed: {e}"))
                self.root.after(0, lambda: messagebox.showerror("Audio Error", 
                    f"Audio test failed.\n\nError: {e}\n\nCheck:\n1. Microphone permissions\n2. Default audio device\n3. Microphone connection"))
        
        threading.Thread(target=audio_test, daemon=True).start()
    
    def open_notepad(self):
        """Open Notepad application"""
        try:
            if self.notepad_process is None or self.notepad_process.poll() is not None:
                self.notepad_process = subprocess.Popen(['notepad.exe'])
                time.sleep(2)  # Give Notepad time to start
                self.status_var.set("📝 Notepad opened")
            else:
                self.status_var.set("📝 Notepad already running")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to open Notepad: {e}")
    
    def start_listening(self):
        """Start speech recognition and notepad"""
        if not self.whisper_model:
            messagebox.showerror("Error", "Please load a Whisper model first!")
            return
        
        try:
            # Open Notepad
            self.open_notepad()
            
            # Update state
            self.is_listening = True
            self.start_button.config(state=tk.DISABLED)
            self.stop_button.config(state=tk.NORMAL)
            self.test_button.config(state=tk.DISABLED)
            self.status_var.set("🎤 Listening... Speak clearly!")
            
            # Clear display
            self.text_display.insert(tk.END, "=== STARTING SPEECH RECOGNITION ===\n\n")
            self.text_display.see(tk.END)
            
            # Start recognition thread
            recognition_thread = threading.Thread(target=self.recognition_loop, daemon=True)
            recognition_thread.start()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start listening: {e}")
            self.stop_listening()
    
    def stop_listening(self):
        """Stop speech recognition"""
        self.is_listening = False
        
        # Update GUI
        self.start_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)
        self.test_button.config(state=tk.NORMAL)
        self.status_var.set("⏹️ Stopped listening")
        self.audio_level_var.set("Audio Level: □□□□□")
        
        self.text_display.insert(tk.END, "\n=== STOPPED RECOGNITION ===\n\n")
        self.text_display.see(tk.END)
    
    def recognition_loop(self):
        """Main recognition loop (runs in separate thread)"""
        stream = None
        try:
            stream = self.microphone.open(format=self.FORMAT,
                                       channels=self.CHANNELS,
                                       rate=self.RATE,
                                       input=True,
                                       frames_per_buffer=self.CHUNK)
            
            while self.is_listening:
                # Record audio chunk
                frames = []
                for i in range(0, int(self.RATE / self.CHUNK * self.RECORD_SECONDS)):
                    if not self.is_listening:
                        break
                    
                    try:
                        data = stream.read(self.CHUNK, exception_on_overflow=False)
                        frames.append(data)
                        
                        # Show audio level
                        audio_data = np.frombuffer(data, dtype=np.int16)
                        volume = np.sqrt(np.mean(audio_data**2))
                        level = min(5, int(volume / 800))  # Adjusted threshold
                        level_display = "■" * level + "□" * (5 - level)
                        self.root.after(0, lambda l=level_display: 
                                      self.audio_level_var.set(f"Audio Level: {l}"))
                        
                    except Exception as e:
                        print(f"Audio read error: {e}")
                        continue
                
                if not self.is_listening:
                    break
                
                # Process audio if we have enough
                if frames:
                    self.root.after(0, lambda: self.status_var.set("🧠 Processing speech..."))
                    
                    temp_file_path = None
                    try:
                        # Create temporary file with proper file descriptor handling
                        temp_fd, temp_file_path = tempfile.mkstemp(suffix=".wav")
                        
                        # Write WAV file using file descriptor and ensure it's closed
                        with os.fdopen(temp_fd, 'wb') as temp_file:
                            wf = wave.open(temp_file, 'wb')
                            wf.setnchannels(self.CHANNELS)
                            wf.setsampwidth(self.microphone.get_sample_size(self.FORMAT))
                            wf.setframerate(self.RATE)
                            wf.writeframes(b''.join(frames))
                            wf.close()  # Ensure wave file is closed
                        
                        # Small delay to ensure file is fully written and closed
                        time.sleep(0.1)
                        
                        # Transcribe with Whisper
                        result = self.whisper_model.transcribe(temp_file_path, language="en")
                        text = result["text"].strip()
                        
                    except Exception as e:
                        print(f"Transcription error: {e}")
                        self.root.after(0, lambda: self.status_var.set("❌ Transcription error, continuing..."))
                        text = ""
                    
                    finally:
                        # Clean up temporary file
                        if temp_file_path and os.path.exists(temp_file_path):
                            try:
                                os.unlink(temp_file_path)
                            except Exception as e:
                                print(f"File cleanup error: {e}")
                    
                    # Process recognized text
                    if text and len(text) > 2:  # Only process substantial text
                        self.root.after(0, lambda t=text: self.process_recognized_text(t))
                    
                    self.root.after(0, lambda: self.status_var.set("🎤 Listening... Speak clearly!"))
                
        except Exception as e:
            print(f"Recognition loop error: {e}")
            self.root.after(0, lambda: self.status_var.set(f"❌ Recognition error: {e}"))
        
        finally:
            if stream:
                stream.stop_stream()
                stream.close()
    
    def process_recognized_text(self, text):
        """Process recognized text (runs in main thread)"""
        try:
            # Format text nicely
            formatted_text = text.strip()
            if formatted_text:
                # Capitalize first letter and add space
                if formatted_text[0].islower():
                    formatted_text = formatted_text[0].upper() + formatted_text[1:]
                formatted_text += " "
                
                # Add to display with timestamp
                timestamp = time.strftime("%H:%M:%S")
                display_text = f"[{timestamp}] {formatted_text.strip()}\n"
                self.text_display.insert(tk.END, display_text)
                self.text_display.see(tk.END)
                
                # Type into Notepad
                self.type_to_notepad(formatted_text)
                
                # Update status
                preview = formatted_text.strip()[:50]
                if len(formatted_text.strip()) > 50:
                    preview += "..."
                self.status_var.set(f"✅ Typed: {preview}")
            
        except Exception as e:
            print(f"Error processing text: {e}")
    
    def type_to_notepad(self, text):
        """Type text into the active window (should be Notepad)"""
        try:
            # Small delay to ensure proper timing
            time.sleep(0.05)
            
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
                try:
                    self.notepad_process.terminate()
                except:
                    pass
        
        self.root.destroy()
    
    def run(self):
        """Run the application"""
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.root.mainloop()

def main():
    """Main function with error handling"""
    try:
        app = WhisperSpeechToNotepad()
        app.run()
    except Exception as e:
        print(f"Application error: {e}")
        messagebox.showerror("Error", f"Failed to start application: {e}")

if __name__ == "__main__":
    # Check dependencies
    missing_deps = []
    try:
        import whisper
    except ImportError:
        missing_deps.append("openai-whisper")
    
    try:
        import pyaudio
    except ImportError:
        missing_deps.append("pyaudio")
    
    try:
        import pynput
    except ImportError:
        missing_deps.append("pynput")
    
    try:
        import numpy
    except ImportError:
        missing_deps.append("numpy")
    
    if missing_deps:
        print(f"Missing dependencies: {', '.join(missing_deps)}")
        print("\nPlease install required packages:")
        print(f"pip install {' '.join(missing_deps)}")
        input("Press Enter to exit...")
        exit(1)
    
    main()