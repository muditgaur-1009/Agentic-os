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
import webrtcvad
import collections
from scipy import signal
import requests  # For Ollama API
import pyttsx3   # For TTS

class MARCUSAssistant:
    def __init__(self):
        # Audio configuration
        self.CHUNK = 320
        self.FORMAT = pyaudio.paInt16
        self.CHANNELS = 1
        self.RATE = 16000

        # Real-time settings
        self.VAD_MODE = 2
        self.FRAME_DURATION_MS = 20
        self.PADDING_DURATION_MS = 300
        self.SILENCE_THRESHOLD = 1.0
        self.MIN_AUDIO_LENGTH = 0.5
        self.MAX_AUDIO_LENGTH = 5.0

        # Components
        self.whisper_model = None
        self.microphone = None
        self.keyboard = Controller()
        self.vad = webrtcvad.Vad(self.VAD_MODE)
        self.tts_engine = pyttsx3.init()
        self.ollama_model = "llama3.2:1b"  # Default Ollama model

        # State
        self.is_listening = False
        self.is_ollama_processing = False  # Track if Ollama is currently processing
        self.is_marcus_mode = False  # Track if MARCUS is active
        self.waiting_for_confirmation = False  # Track if waiting for user confirmation
        self.pending_command = None  # Store command waiting for confirmation
        self.notepad_process = None
        self.audio_queue = queue.Queue()
        self.processing_queue = queue.Queue()
        self.audio_buffer = collections.deque(maxlen=int(self.RATE * self.MAX_AUDIO_LENGTH / self.CHUNK))
        self.speech_frames = []
        self.is_speech_active = False
        self.silence_counter = 0
        
        # MARCUS specific
        self.wake_words = ["marcus", "markus", "marcas", "marc us", "mark us"]  # Wake words to trigger MARCUS
        self.interrupt_words = ["stop", "cancel", "abort", "nevermind", "no"]
        self.confirmation_words = ["yes", "confirm", "execute", "do it", "proceed"]
        self.deactivate_words = ["goodbye", "bye", "deactivate", "sleep", "exit"]

        # GUI
        self.root = None
        self.setup_gui()
        self.load_model()

    def setup_gui(self):
        self.root = tk.Tk()
        self.root.title("MARCUS - Offline Voice Assistant")
        self.root.geometry("900x750")

        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(5, weight=1)

        title_label = ttk.Label(main_frame, text="MARCUS - Offline Voice Assistant",
                               font=("Arial", 16, "bold"))
        title_label.grid(row=0, column=0, pady=(0, 10))

        settings_frame = ttk.LabelFrame(main_frame, text="Settings", padding="10")
        settings_frame.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        settings_frame.columnconfigure(1, weight=1)

        ttk.Label(settings_frame, text="Whisper Model:").grid(row=0, column=0, sticky=tk.W)
        self.model_var = tk.StringVar(value="base")
        model_combo = ttk.Combobox(settings_frame, textvariable=self.model_var,
                                  values=["tiny", "base", "small", "medium"],
                                  state="readonly", width=15)
        model_combo.grid(row=0, column=1, sticky=tk.W, padx=(5, 0))
        ttk.Button(settings_frame, text="Load Model", command=self.load_model).grid(row=0, column=2, padx=(10, 0))

        ttk.Label(settings_frame, text="Ollama Model:").grid(row=1, column=0, sticky=tk.W)
        self.ollama_var = tk.StringVar(value="llama3.2:1b")
        ollama_combo = ttk.Combobox(settings_frame, textvariable=self.ollama_var,
                                  values=["llama3.2:1b"],
                                  state="readonly", width=15)
        ollama_combo.grid(row=1, column=1, sticky=tk.W, padx=(5, 0))

        ttk.Label(settings_frame, text="VAD Sensitivity:").grid(row=2, column=0, sticky=tk.W)
        self.vad_var = tk.StringVar(value="2")
        vad_combo = ttk.Combobox(settings_frame, textvariable=self.vad_var,
                                values=["0", "1", "2", "3"], state="readonly", width=5)
        vad_combo.grid(row=2, column=1, sticky=tk.W, padx=(5, 0))
        vad_combo.bind("<<ComboboxSelected>>", self.update_vad_mode)

        self.model_status_var = tk.StringVar(value="Loading model...")
        model_status_label = ttk.Label(main_frame, textvariable=self.model_status_var,
                                     font=("Arial", 10, "bold"))
        model_status_label.grid(row=2, column=0, pady=(0, 10))

        metrics_frame = ttk.LabelFrame(main_frame, text="Performance Metrics", padding="5")
        metrics_frame.grid(row=3, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        metrics_frame.columnconfigure(0, weight=1)
        metrics_inner = ttk.Frame(metrics_frame)
        metrics_inner.pack(fill=tk.X)
        self.latency_var = tk.StringVar(value="Latency: -- ms")
        ttk.Label(metrics_inner, textvariable=self.latency_var, font=("Arial", 9)).pack(side=tk.LEFT)
        self.processing_time_var = tk.StringVar(value="Processing: -- ms")
        ttk.Label(metrics_inner, textvariable=self.processing_time_var, font=("Arial", 9)).pack(side=tk.LEFT, padx=(20, 0))
        self.words_per_min_var = tk.StringVar(value="WPM: --")
        ttk.Label(metrics_inner, textvariable=self.words_per_min_var, font=("Arial", 9)).pack(side=tk.LEFT, padx=(20, 0))

        control_frame = ttk.Frame(main_frame)
        control_frame.grid(row=4, column=0, pady=(0, 15))
        self.start_button = ttk.Button(control_frame, text="Start Real-Time Recognition",
                                     command=self.start_listening, state=tk.DISABLED)
        self.start_button.pack(side=tk.LEFT, padx=(0, 10))
        self.stop_button = ttk.Button(control_frame, text="Stop Recognition",
                                    command=self.stop_listening, state=tk.DISABLED)
        self.stop_button.pack(side=tk.LEFT, padx=(0, 10))
        self.interrupt_button = ttk.Button(control_frame, text="🚨 Interrupt AI",
                                         command=self.interrupt_ai, state=tk.DISABLED)
        self.interrupt_button.pack(side=tk.LEFT, padx=(0, 10))
        self.notepad_button = ttk.Button(control_frame, text="Open Notepad",
                                       command=self.open_notepad)
        self.notepad_button.pack(side=tk.LEFT, padx=(0, 10))
        self.test_marcus_button = ttk.Button(control_frame, text="Test MARCUS",
                                           command=self.test_marcus_activation)
        self.test_marcus_button.pack(side=tk.LEFT, padx=(0, 10))
        
        # Add text input for testing
        test_frame = ttk.Frame(control_frame)
        test_frame.pack(side=tk.LEFT, padx=(10, 0))
        ttk.Label(test_frame, text="Test:").pack(side=tk.LEFT)
        self.test_entry = ttk.Entry(test_frame, width=15)
        self.test_entry.pack(side=tk.LEFT, padx=(5, 0))
        self.test_entry.bind('<Return>', self.test_text_input)
        ttk.Button(test_frame, text="Send", command=self.test_text_input).pack(side=tk.LEFT, padx=(5, 0))

        display_frame = ttk.LabelFrame(main_frame, text="Real-Time Recognition & AI Chat", padding="10")
        display_frame.grid(row=5, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        display_frame.columnconfigure(0, weight=1)
        display_frame.rowconfigure(3, weight=1)

        self.status_var = tk.StringVar(value="Loading...")
        status_label = ttk.Label(display_frame, textvariable=self.status_var,
                               font=("Arial", 10, "bold"))
        status_label.grid(row=0, column=0, sticky=tk.W, pady=(0, 5))

        indicators_frame = ttk.Frame(display_frame)
        indicators_frame.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        self.audio_level_var = tk.StringVar(value="Audio Level: ■□□□□")
        ttk.Label(indicators_frame, textvariable=self.audio_level_var,
                 font=("Courier", 9)).pack(side=tk.LEFT)
        self.vad_status_var = tk.StringVar(value="🔴 No Speech")
        ttk.Label(indicators_frame, textvariable=self.vad_status_var,
                 font=("Arial", 9)).pack(side=tk.LEFT, padx=(20, 0))
        self.ai_status_var = tk.StringVar(value="🤖 AI Ready")
        ttk.Label(indicators_frame, textvariable=self.ai_status_var,
                 font=("Arial", 9)).pack(side=tk.LEFT, padx=(20, 0))
        self.marcus_status_var = tk.StringVar(value="😴 MARCUS Sleeping")
        ttk.Label(indicators_frame, textvariable=self.marcus_status_var,
                 font=("Arial", 9)).pack(side=tk.LEFT, padx=(20, 0))

        ttk.Label(display_frame, text="Current:", font=("Arial", 9, "bold")).grid(row=2, column=0, sticky=tk.W)
        self.current_text_var = tk.StringVar(value="...")
        current_label = ttk.Label(display_frame, textvariable=self.current_text_var,
                                 font=("Arial", 10), foreground="blue", wraplength=600)
        current_label.grid(row=2, column=0, sticky=(tk.W, tk.E), padx=(60, 0))

        self.text_display = scrolledtext.ScrolledText(display_frame, height=15, wrap=tk.WORD,
                                                     font=("Arial", 10))
        self.text_display.grid(row=3, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        instructions = """
🚀 MARCUS ASSISTANT FEATURES:
• Say "MARCUS" to activate assistant mode
• OS-level task execution with confirmation
• Intent recognition for system commands
• Interrupt with "stop", "cancel", or "no"
• Deactivate with "goodbye", "bye", or "sleep"
• Smart listening: Stops when AI is processing
• Examples: "shutdown PC", "open calculator", "check disk space"
        """
        instructions_label = ttk.Label(main_frame, text=instructions,
                                     font=("Arial", 8), justify=tk.LEFT)
        instructions_label.grid(row=6, column=0, pady=(15, 0), sticky=(tk.W, tk.E))

    def update_vad_mode(self, event=None):
        self.VAD_MODE = int(self.vad_var.get())
        self.vad = webrtcvad.Vad(self.VAD_MODE)
    
    def get_intent_recognition_prompt(self):
        """Create a comprehensive prompt for intent recognition with few-shot examples"""
        return """You are MARCUS, an offline voice assistant that converts user requests into executable system commands.

Your task is to analyze the user's request and determine:
1. The intent (what they want to do)
2. The appropriate command to execute
3. Whether the command is safe to execute

IMPORTANT: Only respond with a JSON object in this exact format:
{
    "intent": "description of what user wants",
    "command": "the exact command to execute",
    "safe": true/false,
    "description": "what this command will do"
}

FEW-SHOT EXAMPLES:

User: "shutdown my computer"
{
    "intent": "shutdown the computer",
    "command": "shutdown /s /t 60",
    "safe": true,
    "description": "Will shutdown the computer in 60 seconds"
}

User: "open calculator"
{
    "intent": "open calculator application",
    "command": "calc.exe",
    "safe": true,
    "description": "Will open the Windows calculator"
}

User: "check disk space on C drive"
{
    "intent": "check disk space",
    "command": "wmic logicaldisk where size!=0 get size,freespace,caption",
    "safe": true,
    "description": "Will show disk space information for all drives"
}

User: "restart my computer"
{
    "intent": "restart the computer",
    "command": "shutdown /r /t 60",
    "safe": true,
    "description": "Will restart the computer in 60 seconds"
}

User: "open notepad"
{
    "intent": "open notepad application",
    "command": "notepad.exe",
    "safe": true,
    "description": "Will open Notepad text editor"
}

User: "show running processes"
{
    "intent": "list running processes",
    "command": "tasklist",
    "safe": true,
    "description": "Will show all running processes"
}

User: "check internet connection"
{
    "intent": "test internet connectivity",
    "command": "ping google.com",
    "safe": true,
    "description": "Will ping Google to test internet connection"
}

User: "open file explorer"
{
    "intent": "open file explorer",
    "command": "explorer.exe",
    "safe": true,
    "description": "Will open Windows File Explorer"
}

User: "delete all my files"
{
    "intent": "delete files",
    "command": "",
    "safe": false,
    "description": "This is a dangerous operation that could cause data loss"
}

User: "format my hard drive"
{
    "intent": "format storage device",
    "command": "",
    "safe": false,
    "description": "This is extremely dangerous and could cause permanent data loss"
}

SAFETY RULES:
- Commands that delete, format, or modify system files are UNSAFE
- Commands that require admin privileges should be marked as potentially unsafe
- Always prefer safer alternatives when available
- If unsure about safety, mark as unsafe

Now analyze this user request and respond with only the JSON object:"""
    
    def execute_command(self, command, description):
        """Execute a system command and return the result"""
        try:
            result = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=30)
            return {
                "success": result.returncode == 0,
                "output": result.stdout,
                "error": result.stderr,
                "return_code": result.returncode
            }
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "output": "",
                "error": "Command timed out after 30 seconds",
                "return_code": -1
            }
        except Exception as e:
            return {
                "success": False,
                "output": "",
                "error": str(e),
                "return_code": -1
            }
    
    def ask_for_confirmation(self, intent, command, description):
        """Ask user for confirmation before executing command"""
        self.waiting_for_confirmation = True
        self.pending_command = {
            "intent": intent,
            "command": command,
            "description": description
        }
        
        confirmation_message = f"MARCUS wants to: {intent}\n\nCommand: {command}\nDescription: {description}\n\nSay 'yes' to confirm or 'no' to cancel."
        
        self.root.after(0, lambda: self.status_var.set("⏳ Waiting for confirmation..."))
        self.root.after(0, lambda: self.current_text_var.set(f"🤔 {confirmation_message[:100]}..."))
        self.root.after(0, lambda: self.marcus_status_var.set("🤔 Waiting for confirmation"))
        
        # Speak the confirmation request
        self.speak_response(confirmation_message)
    
    def process_confirmation(self, text):
        """Process user's confirmation response"""
        if not self.waiting_for_confirmation or not self.pending_command:
            return False
            
        text_lower = text.lower().strip()
        
        # Check for confirmation
        if any(word in text_lower for word in self.confirmation_words):
            self.waiting_for_confirmation = False
            command_info = self.pending_command
            self.pending_command = None
            
            self.root.after(0, lambda: self.status_var.set("⚡ Executing command..."))
            self.root.after(0, lambda: self.marcus_status_var.set("⚡ Executing"))
            
            # Execute the command
            threading.Thread(target=self.execute_pending_command, args=(command_info,), daemon=True).start()
            return True
            
        # Check for cancellation
        elif any(word in text_lower for word in self.interrupt_words):
            self.waiting_for_confirmation = False
            self.pending_command = None
            
            self.root.after(0, lambda: self.status_var.set("❌ Command cancelled"))
            self.root.after(0, lambda: self.current_text_var.set("❌ Command cancelled by user"))
            self.root.after(0, lambda: self.marcus_status_var.set("😴 MARCUS Sleeping"))
            
            self.speak_response("Command cancelled.")
            return True
            
        return False
    
    def execute_pending_command(self, command_info):
        """Execute the pending command in a separate thread"""
        try:
            result = self.execute_command(command_info["command"], command_info["description"])
            
            if result["success"]:
                success_msg = f"Command executed successfully: {command_info['intent']}"
                if result["output"]:
                    success_msg += f"\nOutput: {result['output'][:200]}"
                
                self.root.after(0, lambda: self.status_var.set("✅ Command executed successfully"))
                self.root.after(0, lambda: self.current_text_var.set(f"✅ {success_msg[:100]}..."))
                self.root.after(0, lambda: self.marcus_status_var.set("😴 MARCUS Sleeping"))
                
                # Log the result
                timestamp = time.strftime("%H:%M:%S")
                log_msg = f"[{timestamp}] MARCUS: Executed '{command_info['command']}' - {result['output'][:100]}\n"
                self.root.after(0, lambda: self.text_display.insert(tk.END, log_msg))
                self.root.after(0, lambda: self.text_display.see(tk.END))
                
                self.speak_response(f"Command executed successfully. {command_info['intent']}")
            else:
                error_msg = f"Command failed: {result['error']}"
                self.root.after(0, lambda: self.status_var.set("❌ Command failed"))
                self.root.after(0, lambda: self.current_text_var.set(f"❌ {error_msg[:100]}"))
                self.root.after(0, lambda: self.marcus_status_var.set("😴 MARCUS Sleeping"))
                
                self.speak_response(f"Command failed. {result['error']}")
                
        except Exception as e:
            error_msg = f"Error executing command: {str(e)}"
            self.root.after(0, lambda: self.status_var.set("❌ Command error"))
            self.root.after(0, lambda: self.current_text_var.set(f"❌ {error_msg[:100]}"))
            self.root.after(0, lambda: self.marcus_status_var.set("😴 MARCUS Sleeping"))
            
            self.speak_response(f"Error executing command. {str(e)}")

    def load_model(self):
        def load_in_thread():
            try:
                model_size = self.model_var.get()
                self.root.after(0, lambda: self.model_status_var.set(f"Loading {model_size} model..."))
                self.root.after(0, lambda: self.status_var.set("Loading Whisper model..."))
                self.whisper_model = whisper.load_model(model_size)
                self.microphone = pyaudio.PyAudio()
                self.root.after(0, lambda: self.model_status_var.set(f"✅ {model_size.capitalize()} model loaded!"))
                self.root.after(0, lambda: self.start_button.config(state=tk.NORMAL))
                self.root.after(0, lambda: self.status_var.set("Ready!"))
            except Exception as e:
                error_msg = f"❌ Error loading model: {str(e)}"
                self.root.after(0, lambda: self.model_status_var.set(error_msg))
                self.root.after(0, lambda: self.status_var.set("Model loading failed"))
                self.root.after(0, lambda: messagebox.showerror("Model Error",
                    f"Failed to load Whisper model.\n\nError: {e}"))
        self.start_button.config(state=tk.DISABLED)
        threading.Thread(target=load_in_thread, daemon=True).start()

    def open_notepad(self):
        try:
            if self.notepad_process is None or self.notepad_process.poll() is not None:
                self.notepad_process = subprocess.Popen(['notepad.exe'])
                time.sleep(1)
                self.status_var.set("📝 Notepad opened")
            else:
                self.status_var.set("📝 Notepad already running")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to open Notepad: {e}")

    def start_listening(self):
        if not self.whisper_model:
            messagebox.showerror("Error", "Please load a Whisper model first!")
            return
        try:
            self.open_notepad()
            self.is_listening = True
            self.start_button.config(state=tk.DISABLED)
            self.stop_button.config(state=tk.NORMAL)
            self.interrupt_button.config(state=tk.NORMAL)
            self.status_var.set("🎤 Real-time recognition active!")
            self.audio_buffer.clear()
            self.speech_frames = []
            self.is_speech_active = False
            self.silence_counter = 0
            self.text_display.insert(tk.END, "=== REAL-TIME RECOGNITION STARTED ===\n\n")
            self.text_display.see(tk.END)
            audio_thread = threading.Thread(target=self.audio_capture_loop, daemon=True)
            processing_thread = threading.Thread(target=self.audio_processing_loop, daemon=True)
            audio_thread.start()
            processing_thread.start()
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start listening: {e}")
            self.stop_listening()

    def stop_listening(self):
        self.is_listening = False
        self.is_ollama_processing = False  # Reset Ollama processing state
        self.is_marcus_mode = False  # Reset MARCUS mode
        self.waiting_for_confirmation = False  # Reset confirmation state
        self.pending_command = None  # Clear pending command
        self.start_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)
        self.interrupt_button.config(state=tk.DISABLED)
        self.status_var.set("⏹️ Recognition stopped")
        self.audio_level_var.set("Audio Level: □□□□□")
        self.vad_status_var.set("🔴 No Speech")
        self.ai_status_var.set("🤖 AI Ready")
        self.marcus_status_var.set("😴 MARCUS Sleeping")
        self.current_text_var.set("...")
        self.latency_var.set("Latency: -- ms")
        self.processing_time_var.set("Processing: -- ms")
        self.words_per_min_var.set("WPM: --")
        self.text_display.insert(tk.END, "\n=== RECOGNITION STOPPED ===\n\n")
        self.text_display.see(tk.END)

    def enhance_audio(self, audio_data):
        audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32)
        max_val = np.max(np.abs(audio_np))
        if max_val > 0:
            target_level = 16000
            gain = min(target_level / max_val, 4.0)
            audio_np *= gain
        sos = signal.butter(2, 80, btype='high', fs=self.RATE, output='sos')
        audio_np = signal.sosfilt(sos, audio_np)
        audio_enhanced = np.clip(audio_np, -32768, 32767).astype(np.int16)
        return audio_enhanced.tobytes()

    def audio_capture_loop(self):
        stream = None
        try:
            stream = self.microphone.open(format=self.FORMAT,
                                        channels=self.CHANNELS,
                                        rate=self.RATE,
                                        input=True,
                                        frames_per_buffer=self.CHUNK)
            while self.is_listening:
                try:
                    data = stream.read(self.CHUNK, exception_on_overflow=False)
                    enhanced_data = self.enhance_audio(data)
                    try:
                        is_speech = self.vad.is_speech(enhanced_data, self.RATE)
                    except:
                        is_speech = False
                    audio_data = np.frombuffer(enhanced_data, dtype=np.int16)
                    volume = np.sqrt(np.mean(audio_data**2))
                    level = min(5, int(volume / 800))
                    level_display = "■" * level + "□" * (5 - level)
                    
                    # Update status based on Ollama processing state
                    if self.is_ollama_processing:
                        speech_status = "🤖 AI Processing..."
                        self.root.after(0, lambda: self.vad_status_var.set(speech_status))
                        self.root.after(0, lambda l=level_display: self.audio_level_var.set(f"Audio Level: {l}"))
                        # Skip speech processing when Ollama is working
                        self.audio_buffer.append(enhanced_data)
                        continue
                    else:
                        speech_status = "🟢 Speech Active" if is_speech else "🔴 Listening..."
                        self.root.after(0, lambda l=level_display: self.audio_level_var.set(f"Audio Level: {l}"))
                        self.root.after(0, lambda s=speech_status: self.vad_status_var.set(s))
                    if is_speech:
                        if not self.is_speech_active:
                            padding_frames = min(len(self.audio_buffer),
                                               int(self.PADDING_DURATION_MS * self.RATE / 1000 / self.CHUNK))
                            self.speech_frames.extend(list(self.audio_buffer)[-padding_frames:])
                        self.is_speech_active = True
                        self.silence_counter = 0
                        self.speech_frames.append(enhanced_data)
                        self.root.after(0, lambda: self.current_text_var.set("🎤 Recording speech..."))
                    else:
                        if self.is_speech_active:
                            self.silence_counter += 1
                            self.speech_frames.append(enhanced_data)
                            silence_duration = self.silence_counter * self.FRAME_DURATION_MS / 1000
                            if silence_duration >= self.SILENCE_THRESHOLD:
                                if self.speech_frames:
                                    audio_duration = len(self.speech_frames) * self.FRAME_DURATION_MS / 1000
                                    if audio_duration >= self.MIN_AUDIO_LENGTH:
                                        self.processing_queue.put((list(self.speech_frames), time.time()))
                                        self.root.after(0, lambda: self.current_text_var.set("🧠 Processing speech..."))
                                self.speech_frames = []
                                self.is_speech_active = False
                                self.silence_counter = 0
                    self.audio_buffer.append(enhanced_data)
                    if len(self.speech_frames) > int(self.MAX_AUDIO_LENGTH * self.RATE / self.CHUNK):
                        if self.speech_frames:
                            self.processing_queue.put((list(self.speech_frames), time.time()))
                        self.speech_frames = []
                        self.is_speech_active = False
                        self.silence_counter = 0
                except Exception as e:
                    print(f"Audio capture error: {e}")
                    continue
        except Exception as e:
            print(f"Audio capture loop error: {e}")
            self.root.after(0, lambda: self.status_var.set(f"❌ Audio capture error: {e}"))
        finally:
            if stream:
                stream.stop_stream()
                stream.close()

    def audio_processing_loop(self):
        while self.is_listening or not self.processing_queue.empty():
            try:
                try:
                    speech_frames, capture_time = self.processing_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                start_processing = time.time()
                audio_data = b''.join(speech_frames)
                audio_duration = len(speech_frames) * self.FRAME_DURATION_MS / 1000
                if audio_duration < self.MIN_AUDIO_LENGTH:
                    continue
                temp_file_path = None
                try:
                    temp_fd, temp_file_path = tempfile.mkstemp(suffix=".wav")
                    with os.fdopen(temp_fd, 'wb') as temp_file:
                        wf = wave.open(temp_file, 'wb')
                        wf.setnchannels(self.CHANNELS)
                        wf.setsampwidth(self.microphone.get_sample_size(self.FORMAT))
                        wf.setframerate(self.RATE)
                        wf.writeframes(audio_data)
                        wf.close()
                    transcribe_options = {
                        "language": "en",
                        "task": "transcribe",
                    }
                    result = self.whisper_model.transcribe(temp_file_path, **transcribe_options)
                    text = result["text"].strip()
                finally:
                    if temp_file_path and os.path.exists(temp_file_path):
                        try:
                            os.unlink(temp_file_path)
                        except:
                            pass
                end_processing = time.time()
                processing_time = (end_processing - start_processing) * 1000
                total_latency = (end_processing - capture_time) * 1000
                self.root.after(0, lambda pt=processing_time:
                              self.processing_time_var.set(f"Processing: {pt:.0f} ms"))
                self.root.after(0, lambda tl=total_latency:
                              self.latency_var.set(f"Latency: {tl:.0f} ms"))
                if text and len(text) > 1:
                    word_count = len(text.split())
                    if audio_duration > 0:
                        wpm = (word_count / audio_duration) * 60
                        self.root.after(0, lambda w=wpm:
                                      self.words_per_min_var.set(f"WPM: {w:.0f}"))
                    self.root.after(0, lambda t=text: self.process_recognized_text(t))
                else:
                    self.root.after(0, lambda: self.current_text_var.set("..."))
            except Exception as e:
                print(f"Processing error: {e}")
                self.root.after(0, lambda: self.current_text_var.set("❌ Processing error"))
                continue

    def process_recognized_text(self, text):
        try:
            formatted_text = self.smart_format_text(text)
            if formatted_text:
                timestamp = time.strftime("%H:%M:%S")
                display_text = f"[{timestamp}] You: {formatted_text.strip()}\n"
                self.text_display.insert(tk.END, display_text)
                self.text_display.see(tk.END)
                
                # Check for wake word to activate MARCUS (use original text too)
                text_lower = formatted_text.lower().strip()
                original_lower = text.lower().strip()
                print(f"DEBUG: Original text: '{original_lower}'")  # Debug output
                print(f"DEBUG: Formatted text: '{text_lower}'")  # Debug output
                
                # Check if any wake word is in the text (check both original and formatted)
                for wake_word in self.wake_words:
                    if wake_word in text_lower or wake_word in original_lower:
                        print(f"DEBUG: Wake word '{wake_word}' detected in '{text_lower}' or '{original_lower}'")  # Debug output
                        self.activate_marcus_mode()
                        return
                
                # Check for interrupt words
                if any(interrupt_word in text_lower for interrupt_word in self.interrupt_words):
                    if self.process_confirmation(formatted_text):
                        return
                
                # Check for deactivate words
                if any(deactivate_word in text_lower for deactivate_word in self.deactivate_words):
                    if self.is_marcus_mode:
                        self.deactivate_marcus_mode()
                        return
                
                # If MARCUS is active, process as command
                if self.is_marcus_mode:
                    threading.Thread(target=self.process_marcus_command, args=(formatted_text,), daemon=True).start()
                    return
                
                # If waiting for confirmation, process confirmation
                if self.waiting_for_confirmation:
                    if self.process_confirmation(formatted_text):
                        return
                
                # Default behavior - type to notepad and chat
                self.type_to_notepad(formatted_text)
                preview = formatted_text.strip()[:100]
                if len(formatted_text.strip()) > 100:
                    preview += "..."
                self.current_text_var.set(f"✅ {preview}")
                self.status_var.set(f"🎤 Real-time recognition active - Last: {len(text.split())} words")
                
                # --- Ollama integration for regular chat ---
                threading.Thread(target=self.process_with_ollama, args=(formatted_text,), daemon=True).start()
        except Exception as e:
            print(f"Error processing text: {e}")
            self.current_text_var.set("❌ Text processing error")
    
    def activate_marcus_mode(self):
        """Activate MARCUS assistant mode"""
        self.is_marcus_mode = True
        self.root.after(0, lambda: self.status_var.set("🤖 MARCUS is listening..."))
        self.root.after(0, lambda: self.current_text_var.set("🤖 MARCUS activated! What can I do for you?"))
        self.root.after(0, lambda: self.marcus_status_var.set("🤖 MARCUS Active"))
        
        # Log activation
        timestamp = time.strftime("%H:%M:%S")
        log_msg = f"[{timestamp}] MARCUS: Activated and ready for commands\n"
        self.text_display.insert(tk.END, log_msg)
        self.text_display.see(tk.END)
        
        self.speak_response("MARCUS activated. What can I do for you?")
    
    def deactivate_marcus_mode(self):
        """Deactivate MARCUS assistant mode"""
        self.is_marcus_mode = False
        self.waiting_for_confirmation = False
        self.pending_command = None
        
        self.root.after(0, lambda: self.status_var.set("😴 MARCUS deactivated"))
        self.root.after(0, lambda: self.current_text_var.set("😴 MARCUS is now sleeping"))
        self.root.after(0, lambda: self.marcus_status_var.set("😴 MARCUS Sleeping"))
        
        # Log deactivation
        timestamp = time.strftime("%H:%M:%S")
        log_msg = f"[{timestamp}] MARCUS: Deactivated and sleeping\n"
        self.text_display.insert(tk.END, log_msg)
        self.text_display.see(tk.END)
        
        self.speak_response("MARCUS deactivated. Goodbye!")
    
    def interrupt_ai(self):
        """Interrupt AI processing and reset states"""
        # Stop any ongoing AI processing
        self.is_ollama_processing = False
        self.is_marcus_mode = False
        self.waiting_for_confirmation = False
        self.pending_command = None
        
        # Update UI
        self.root.after(0, lambda: self.status_var.set("🚨 AI interrupted by user"))
        self.root.after(0, lambda: self.current_text_var.set("🚨 AI processing interrupted"))
        self.root.after(0, lambda: self.ai_status_var.set("🤖 AI Ready"))
        self.root.after(0, lambda: self.marcus_status_var.set("😴 MARCUS Sleeping"))
        
        # Log the interruption
        timestamp = time.strftime("%H:%M:%S")
        log_msg = f"[{timestamp}] User: 🚨 AI processing interrupted\n"
        self.text_display.insert(tk.END, log_msg)
        self.text_display.see(tk.END)
        
        # Speak interruption message
        self.speak_response("AI processing interrupted.")
    
    def test_marcus_activation(self):
        """Test MARCUS activation manually"""
        print("DEBUG: Testing MARCUS activation manually")
        self.activate_marcus_mode()
    
    def test_text_input(self, event=None):
        """Test text input for wake word detection"""
        test_text = self.test_entry.get().strip()
        if test_text:
            print(f"DEBUG: Testing text input: '{test_text}'")
            self.test_entry.delete(0, tk.END)
            # Process the text as if it came from speech recognition
            self.process_recognized_text(test_text)
    
    def process_marcus_command(self, user_text):
        """Process user command in MARCUS mode"""
        try:
            # Set processing flag
            self.is_ollama_processing = True
            self.root.after(0, lambda: self.status_var.set("🧠 MARCUS is analyzing your request..."))
            self.root.after(0, lambda: self.current_text_var.set("🧠 Analyzing command..."))
            self.root.after(0, lambda: self.marcus_status_var.set("🧠 Analyzing"))
            
            # Create the full prompt for intent recognition
            full_prompt = self.get_intent_recognition_prompt() + f"\n\nUser: \"{user_text}\""
            
            model_name = self.ollama_var.get()
            ollama_url = f"http://localhost:11434/api/generate"
            payload = {
                "model": model_name,
                "prompt": full_prompt,
                "stream": False
            }
            
            response = requests.post(ollama_url, json=payload, timeout=30)
            if response.status_code == 200:
                result = response.json()
                ai_response = result.get("response", "").strip()
                
                # Try to parse JSON response
                try:
                    import json
                    command_data = json.loads(ai_response)
                    
                    if command_data.get("safe", False) and command_data.get("command"):
                        # Safe command - ask for confirmation
                        self.ask_for_confirmation(
                            command_data["intent"],
                            command_data["command"],
                            command_data["description"]
                        )
                    else:
                        # Unsafe command or no command
                        if not command_data.get("safe", False):
                            self.root.after(0, lambda: self.status_var.set("⚠️ Unsafe command detected"))
                            self.root.after(0, lambda: self.current_text_var.set("⚠️ This command is unsafe and cannot be executed"))
                            self.root.after(0, lambda: self.marcus_status_var.set("😴 MARCUS Sleeping"))
                            self.speak_response("This command is unsafe and cannot be executed for your protection.")
                        else:
                            self.root.after(0, lambda: self.status_var.set("❓ Command not recognized"))
                            self.root.after(0, lambda: self.current_text_var.set("❓ I didn't understand that command"))
                            self.root.after(0, lambda: self.marcus_status_var.set("😴 MARCUS Sleeping"))
                            self.speak_response("I didn't understand that command. Please try again.")
                        
                        self.is_marcus_mode = False
                        
                except json.JSONDecodeError:
                    # If JSON parsing fails, treat as regular chat
                    self.root.after(0, lambda: self.text_display.insert(tk.END, f"[{time.strftime('%H:%M:%S')}] MARCUS: {ai_response}\n"))
                    self.root.after(0, lambda: self.text_display.see(tk.END))
                    self.speak_response(ai_response)
                    self.is_marcus_mode = False
                    
            else:
                self.root.after(0, lambda: self.status_var.set("❌ MARCUS processing failed"))
                self.root.after(0, lambda: self.current_text_var.set("❌ Failed to process command"))
                self.root.after(0, lambda: self.marcus_status_var.set("😴 MARCUS Sleeping"))
                self.speak_response("Sorry, I couldn't process that command.")
                self.is_marcus_mode = False
                
        except Exception as e:
            self.root.after(0, lambda: self.status_var.set("❌ MARCUS error"))
            self.root.after(0, lambda: self.current_text_var.set(f"❌ Error: {str(e)[:100]}"))
            self.root.after(0, lambda: self.marcus_status_var.set("😴 MARCUS Sleeping"))
            self.speak_response(f"Sorry, there was an error processing your command.")
            self.is_marcus_mode = False
        finally:
            # Clear processing flag
            self.is_ollama_processing = False

    def process_with_ollama(self, user_text):
        try:
            # Set Ollama processing flag to stop listening
            self.is_ollama_processing = True
            self.root.after(0, lambda: self.status_var.set("🤖 AI is thinking..."))
            self.root.after(0, lambda: self.current_text_var.set("🤖 Processing your request..."))
            self.root.after(0, lambda: self.ai_status_var.set("🤖 AI Processing..."))
            
            model_name = self.ollama_var.get()
            ollama_url = f"http://localhost:11434/api/generate"
            payload = {
                "model": model_name,
                "prompt": user_text,
                "stream": False
            }
            response = requests.post(ollama_url, json=payload, timeout=30)
            if response.status_code == 200:
                result = response.json()
                ai_text = result.get("response", "").strip()
                if ai_text:
                    timestamp = time.strftime("%H:%M:%S")
                    display_text = f"[{timestamp}] AI: {ai_text}\n"
                    self.root.after(0, lambda: self.text_display.insert(tk.END, display_text))
                    self.root.after(0, lambda: self.text_display.see(tk.END))
                    self.root.after(0, lambda: self.current_text_var.set(f"🤖 {ai_text[:100]}"))
                    self.speak_response(ai_text)
            else:
                self.root.after(0, lambda: self.text_display.insert(tk.END, "[AI Error] Ollama did not respond.\n"))
        except Exception as e:
            self.root.after(0, lambda: self.text_display.insert(tk.END, f"[AI Error] {e}\n"))
        finally:
            # Clear Ollama processing flag to resume listening
            self.is_ollama_processing = False
            self.root.after(0, lambda: self.status_var.set("🎤 Real-time recognition active!"))
            self.root.after(0, lambda: self.current_text_var.set("..."))
            self.root.after(0, lambda: self.ai_status_var.set("🤖 AI Ready"))

    def smart_format_text(self, text):
        if not text:
            return ""
        text = text.strip()
        if text and text[0].islower():
            text = text[0].upper() + text[1:]
        if text and not text.endswith(('.', '!', '?', ':', ';')):
            words = text.split()
            if len(words) >= 3:
                text += "."
        text += " "
        return text

    def type_to_notepad(self, text):
        try:
            typing_delay = max(0.001, min(0.05, len(text) / 1000))
            time.sleep(typing_delay)
            self.keyboard.type(text)
        except Exception as e:
            print(f"Typing error: {e}")

    def speak_response(self, text):
        try:
            self.tts_engine.say(text)
            self.tts_engine.runAndWait()
        except Exception as e:
            print(f"TTS error: {e}")

    def on_closing(self):
        self.stop_listening()
        time.sleep(0.5)
        if self.microphone:
            self.microphone.terminate()
        if self.notepad_process and self.notepad_process.poll() is None:
            if messagebox.askyesno("Close Notepad", "Close Notepad as well?"):
                try:
                    self.notepad_process.terminate()
                except:
                    pass
        if self.tts_engine:
            try:
                self.tts_engine.stop()
            except:
                pass
        self.root.destroy()

    def run(self):
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.root.mainloop()

def main():
    missing_deps = []
    required_packages = [
        ("whisper", "openai-whisper"),
        ("pyaudio", "pyaudio"),
        ("pynput", "pynput"),
        ("numpy", "numpy"),
        ("webrtcvad", "webrtcvad"),
        ("scipy", "scipy"),
        ("requests", "requests"),
        ("pyttsx3", "pyttsx3"),
    ]
    for module, package in required_packages:
        try:
            __import__(module)
        except ImportError:
            missing_deps.append(package)
    if missing_deps:
        print(f"Missing dependencies: {', '.join(missing_deps)}")
        print("\nPlease install required packages:")
        print(f"pip install {' '.join(missing_deps)}")
        print("\nFor webrtcvad on Windows, you may need:")
        print("pip install webrtcvad-wheels")
        input("Press Enter to exit...")
        exit(1)
    # Check Ollama server
    try:
        r = requests.get("http://localhost:11434")
        if r.status_code != 200:
            print("Ollama server not running. Please start Ollama.")
            input("Press Enter to exit...")
            exit(1)
    except Exception:
        print("Ollama server not running. Please start Ollama.")
        input("Press Enter to exit...")
        exit(1)
    app = MARCUSAssistant()
    app.run()

if __name__ == "__main__":
    main()