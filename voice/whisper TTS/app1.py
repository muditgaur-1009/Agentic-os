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
import io
from scipy import signal

class OptimizedWhisperSpeechToText:
    def __init__(self):
        # Audio configuration - optimized for real-time
        self.CHUNK = 320  # 20ms chunks for VAD (Voice Activity Detection)
        self.FORMAT = pyaudio.paInt16
        self.CHANNELS = 1
        self.RATE = 16000  # Whisper's native sample rate
        
        # Real-time processing settings
        self.VAD_MODE = 2  # Aggressive VAD (0=least aggressive, 3=most aggressive)
        self.FRAME_DURATION_MS = 20  # 20ms frames for VAD
        self.PADDING_DURATION_MS = 300  # Padding around speech
        self.SILENCE_THRESHOLD = 1.0  # Seconds of silence before processing
        self.MIN_AUDIO_LENGTH = 0.5  # Minimum audio length to process (seconds)
        self.MAX_AUDIO_LENGTH = 5.0  # Maximum audio length to prevent memory issues
        
        # Initialize components
        self.whisper_model = None
        self.microphone = None
        self.keyboard = Controller()
        self.vad = webrtcvad.Vad(self.VAD_MODE)
        
        # State management
        self.is_listening = False
        self.notepad_process = None
        self.audio_queue = queue.Queue()
        self.processing_queue = queue.Queue()
        
        # Audio buffering for real-time processing
        self.audio_buffer = collections.deque(maxlen=int(self.RATE * self.MAX_AUDIO_LENGTH / self.CHUNK))
        self.speech_frames = []
        self.is_speech_active = False
        self.silence_counter = 0
        
        # Performance optimization
        self.last_transcription_time = 0
        self.transcription_cache = {}  # Simple cache for duplicate audio
        
        # GUI
        self.root = None
        self.setup_gui()
        
        # Load Whisper model
        self.load_model()
    
    def setup_gui(self):
        """Setup the optimized GUI interface"""
        self.root = tk.Tk()
        self.root.title("Optimized Real-Time Whisper Speech-to-Text")
        self.root.geometry("800x700")
        
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(5, weight=1)
        
        # Title
        title_label = ttk.Label(main_frame, text="Real-Time Optimized Whisper Speech-to-Text", 
                               font=("Arial", 16, "bold"))
        title_label.grid(row=0, column=0, pady=(0, 10))
        
        # Model and optimization settings frame
        settings_frame = ttk.LabelFrame(main_frame, text="Optimization Settings", padding="10")
        settings_frame.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        settings_frame.columnconfigure(1, weight=1)
        
        # Model selection
        ttk.Label(settings_frame, text="Model Size:").grid(row=0, column=0, sticky=tk.W)
        self.model_var = tk.StringVar(value="base")
        model_combo = ttk.Combobox(settings_frame, textvariable=self.model_var, 
                                  values=["tiny", "base", "small", "medium"],
                                  state="readonly", width=15)
        model_combo.grid(row=0, column=1, sticky=tk.W, padx=(5, 0))
        
        ttk.Button(settings_frame, text="Load Model", 
                  command=self.load_model).grid(row=0, column=2, padx=(10, 0))
        
        # VAD sensitivity
        ttk.Label(settings_frame, text="VAD Sensitivity:").grid(row=1, column=0, sticky=tk.W)
        self.vad_var = tk.StringVar(value="2")
        vad_combo = ttk.Combobox(settings_frame, textvariable=self.vad_var, 
                                values=["0", "1", "2", "3"], state="readonly", width=5)
        vad_combo.grid(row=1, column=1, sticky=tk.W, padx=(5, 0))
        vad_combo.bind("<<ComboboxSelected>>", self.update_vad_mode)
        
        ttk.Label(settings_frame, text="(0=less sensitive, 3=most sensitive)", 
                 font=("Arial", 8)).grid(row=1, column=2, sticky=tk.W, padx=(10, 0))
        
        # Audio processing options
        ttk.Label(settings_frame, text="Audio Enhancement:").grid(row=2, column=0, sticky=tk.W)
        self.noise_reduction_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(settings_frame, text="Noise Reduction", 
                       variable=self.noise_reduction_var).grid(row=2, column=1, sticky=tk.W, padx=(5, 0))
        
        self.auto_gain_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(settings_frame, text="Auto Gain Control", 
                       variable=self.auto_gain_var).grid(row=2, column=2, sticky=tk.W, padx=(10, 0))
        
        # Real-time settings
        ttk.Label(settings_frame, text="Processing Mode:").grid(row=3, column=0, sticky=tk.W)
        self.processing_mode_var = tk.StringVar(value="balanced")
        mode_combo = ttk.Combobox(settings_frame, textvariable=self.processing_mode_var, 
                                 values=["speed", "balanced", "accuracy"], 
                                 state="readonly", width=15)
        mode_combo.grid(row=3, column=1, sticky=tk.W, padx=(5, 0))
        mode_combo.bind("<<ComboboxSelected>>", self.update_processing_mode)
        
        # Model status
        self.model_status_var = tk.StringVar(value="Loading model...")
        model_status_label = ttk.Label(main_frame, textvariable=self.model_status_var, 
                                     font=("Arial", 10, "bold"))
        model_status_label.grid(row=2, column=0, pady=(0, 10))
        
        # Performance metrics frame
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
        
        # Control buttons frame
        control_frame = ttk.Frame(main_frame)
        control_frame.grid(row=4, column=0, pady=(0, 15))
        
        # Buttons
        self.start_button = ttk.Button(control_frame, text="Start Real-Time Recognition", 
                                     command=self.start_listening, state=tk.DISABLED)
        self.start_button.pack(side=tk.LEFT, padx=(0, 10))
        
        self.stop_button = ttk.Button(control_frame, text="Stop Recognition", 
                                    command=self.stop_listening, state=tk.DISABLED)
        self.stop_button.pack(side=tk.LEFT, padx=(0, 10))
        
        self.notepad_button = ttk.Button(control_frame, text="Open Notepad", 
                                       command=self.open_notepad)
        self.notepad_button.pack(side=tk.LEFT, padx=(0, 10))
        
        self.calibrate_button = ttk.Button(control_frame, text="Calibrate Audio", 
                                         command=self.calibrate_audio)
        self.calibrate_button.pack(side=tk.LEFT)
        
        # Status and recognition display
        display_frame = ttk.LabelFrame(main_frame, text="Real-Time Recognition & Status", padding="10")
        display_frame.grid(row=5, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        display_frame.columnconfigure(0, weight=1)
        display_frame.rowconfigure(3, weight=1)
        
        # Status
        self.status_var = tk.StringVar(value="Loading...")
        status_label = ttk.Label(display_frame, textvariable=self.status_var, 
                               font=("Arial", 10, "bold"))
        status_label.grid(row=0, column=0, sticky=tk.W, pady=(0, 5))
        
        # Audio level and VAD indicator
        indicators_frame = ttk.Frame(display_frame)
        indicators_frame.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        
        self.audio_level_var = tk.StringVar(value="Audio Level: ■□□□□")
        ttk.Label(indicators_frame, textvariable=self.audio_level_var, 
                 font=("Courier", 9)).pack(side=tk.LEFT)
        
        self.vad_status_var = tk.StringVar(value="🔴 No Speech")
        ttk.Label(indicators_frame, textvariable=self.vad_status_var, 
                 font=("Arial", 9)).pack(side=tk.LEFT, padx=(20, 0))
        
        # Current partial transcription (for immediate feedback)
        ttk.Label(display_frame, text="Current:", font=("Arial", 9, "bold")).grid(row=2, column=0, sticky=tk.W)
        self.current_text_var = tk.StringVar(value="...")
        current_label = ttk.Label(display_frame, textvariable=self.current_text_var, 
                                 font=("Arial", 10), foreground="blue", wraplength=600)
        current_label.grid(row=2, column=0, sticky=(tk.W, tk.E), padx=(60, 0))
        
        # Recognition text display
        self.text_display = scrolledtext.ScrolledText(display_frame, height=15, wrap=tk.WORD,
                                                     font=("Arial", 10))
        self.text_display.grid(row=3, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Instructions
        instructions = """
🚀 REAL-TIME OPTIMIZATION FEATURES:

• Voice Activity Detection (VAD): Only processes when speech is detected
• Adaptive Audio Processing: Noise reduction and auto-gain control
• Smart Buffering: Processes speech in optimal chunks for minimum latency
• Performance Monitoring: Real-time latency and processing time metrics
• Multiple Processing Modes: Speed/Balanced/Accuracy optimization

💡 FOR BEST REAL-TIME PERFORMANCE:
• Use 'tiny' or 'base' model for lowest latency
• Select 'speed' mode for fastest processing
• Calibrate audio levels before starting
• Keep Notepad window focused
• Speak clearly with minimal background noise
• Use a good quality microphone with noise cancellation

🔧 PROCESSING MODES:
• Speed: Fastest transcription, lower accuracy (~200-500ms latency)
• Balanced: Good speed/accuracy balance (~500-1000ms latency)
• Accuracy: Best accuracy, higher latency (~1000-2000ms latency)
        """
        
        instructions_label = ttk.Label(main_frame, text=instructions, 
                                     font=("Arial", 8), justify=tk.LEFT)
        instructions_label.grid(row=6, column=0, pady=(15, 0), sticky=(tk.W, tk.E))
    
    def update_vad_mode(self, event=None):
        """Update VAD sensitivity"""
        self.VAD_MODE = int(self.vad_var.get())
        self.vad = webrtcvad.Vad(self.VAD_MODE)
    
    def update_processing_mode(self, event=None):
        """Update processing parameters based on mode"""
        mode = self.processing_mode_var.get()
        if mode == "speed":
            self.SILENCE_THRESHOLD = 0.5
            self.MIN_AUDIO_LENGTH = 0.3
            self.MAX_AUDIO_LENGTH = 3.0
        elif mode == "balanced":
            self.SILENCE_THRESHOLD = 0.8
            self.MIN_AUDIO_LENGTH = 0.5
            self.MAX_AUDIO_LENGTH = 5.0
        else:  # accuracy
            self.SILENCE_THRESHOLD = 1.2
            self.MIN_AUDIO_LENGTH = 0.8
            self.MAX_AUDIO_LENGTH = 8.0
    
    def enhance_audio(self, audio_data):
        """Apply audio enhancements for better recognition"""
        if not self.noise_reduction_var.get() and not self.auto_gain_var.get():
            return audio_data
        
        # Convert to numpy array
        audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32)
        
        # Auto gain control
        if self.auto_gain_var.get():
            # Normalize audio level
            max_val = np.max(np.abs(audio_np))
            if max_val > 0:
                target_level = 16000  # Target amplitude
                gain = min(target_level / max_val, 4.0)  # Limit gain to 4x
                audio_np *= gain
        
        # Simple noise reduction (high-pass filter)
        if self.noise_reduction_var.get():
            # High-pass filter to remove low-frequency noise
            sos = signal.butter(2, 80, btype='high', fs=self.RATE, output='sos')
            audio_np = signal.sosfilt(sos, audio_np)
        
        # Convert back to int16
        audio_enhanced = np.clip(audio_np, -32768, 32767).astype(np.int16)
        return audio_enhanced.tobytes()
    
    def load_model(self):
        """Load the Whisper model with optimizations"""
        def load_in_thread():
            try:
                model_size = self.model_var.get()
                self.root.after(0, lambda: self.model_status_var.set(f"Loading {model_size} model..."))
                self.root.after(0, lambda: self.status_var.set("Loading optimized Whisper model..."))
                
                # Load Whisper model
                self.whisper_model = whisper.load_model(model_size)
                
                # Initialize microphone with optimized settings
                self.microphone = pyaudio.PyAudio()
                
                # Update processing mode
                self.update_processing_mode()
                
                # Update GUI
                self.root.after(0, lambda: self.model_status_var.set(f"✅ {model_size.capitalize()} model loaded & optimized!"))
                self.root.after(0, lambda: self.start_button.config(state=tk.NORMAL))
                self.root.after(0, lambda: self.calibrate_button.config(state=tk.NORMAL))
                self.root.after(0, lambda: self.status_var.set("Ready! Calibrate audio or start recognition"))
                
            except Exception as e:
                error_msg = f"❌ Error loading model: {str(e)}"
                self.root.after(0, lambda: self.model_status_var.set(error_msg))
                self.root.after(0, lambda: self.status_var.set("Model loading failed"))
                self.root.after(0, lambda: messagebox.showerror("Model Error", 
                    f"Failed to load Whisper model.\n\nError: {e}"))
        
        # Disable buttons while loading
        self.start_button.config(state=tk.DISABLED)
        self.calibrate_button.config(state=tk.DISABLED)
        
        # Load model in separate thread
        threading.Thread(target=load_in_thread, daemon=True).start()
    
    def calibrate_audio(self):
        """Calibrate audio levels and VAD sensitivity"""
        if not self.whisper_model:
            messagebox.showerror("Error", "Please load a model first!")
            return
        
        def calibration():
            try:
                self.root.after(0, lambda: self.status_var.set("🎙️ Calibrating... Please speak normally for 5 seconds"))
                
                stream = self.microphone.open(format=self.FORMAT,
                                            channels=self.CHANNELS,
                                            rate=self.RATE,
                                            input=True,
                                            frames_per_buffer=self.CHUNK)
                
                levels = []
                vad_results = []
                
                for i in range(250):  # 5 seconds at 20ms chunks
                    data = stream.read(self.CHUNK)
                    
                    # Audio level
                    audio_data = np.frombuffer(data, dtype=np.int16)
                    volume = np.sqrt(np.mean(audio_data**2))
                    levels.append(volume)
                    
                    # VAD test
                    try:
                        is_speech = self.vad.is_speech(data, self.RATE)
                        vad_results.append(is_speech)
                    except:
                        vad_results.append(False)
                    
                    # Update display
                    level = min(5, int(volume / 800))
                    level_display = "■" * level + "□" * (5 - level)
                    speech_indicator = "🟢 Speech Detected" if vad_results[-1] else "🔴 No Speech"
                    
                    self.root.after(0, lambda l=level_display: self.audio_level_var.set(f"Audio Level: {l}"))
                    self.root.after(0, lambda s=speech_indicator: self.vad_status_var.set(s))
                
                stream.stop_stream()
                stream.close()
                
                # Calculate calibration results
                avg_level = np.mean(levels)
                speech_detection_rate = np.mean(vad_results) * 100
                
                # Provide feedback
                feedback = f"✅ Calibration Complete!\n\n"
                feedback += f"Average Audio Level: {avg_level:.0f}\n"
                feedback += f"Speech Detection Rate: {speech_detection_rate:.1f}%\n\n"
                
                if avg_level < 500:
                    feedback += "⚠️ Audio level is low. Move closer to microphone or increase input volume.\n"
                elif avg_level > 3000:
                    feedback += "⚠️ Audio level is high. Move away from microphone or decrease input volume.\n"
                else:
                    feedback += "✅ Audio level is optimal.\n"
                
                if speech_detection_rate < 70:
                    feedback += "⚠️ Low speech detection. Consider increasing VAD sensitivity.\n"
                elif speech_detection_rate > 95:
                    feedback += "⚠️ High speech detection (may include noise). Consider decreasing VAD sensitivity.\n"
                else:
                    feedback += "✅ Speech detection is working well.\n"
                
                self.root.after(0, lambda: messagebox.showinfo("Calibration Results", feedback))
                self.root.after(0, lambda: self.status_var.set("🎯 Calibration complete - Ready for real-time recognition"))
                
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Calibration Error", f"Failed to calibrate: {e}"))
        
        threading.Thread(target=calibration, daemon=True).start()
    
    def open_notepad(self):
        """Open Notepad application"""
        try:
            if self.notepad_process is None or self.notepad_process.poll() is not None:
                self.notepad_process = subprocess.Popen(['notepad.exe'])
                time.sleep(1)  # Reduced wait time
                self.status_var.set("📝 Notepad opened")
            else:
                self.status_var.set("📝 Notepad already running")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to open Notepad: {e}")
    
    def start_listening(self):
        """Start real-time speech recognition"""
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
            self.calibrate_button.config(state=tk.DISABLED)
            self.status_var.set("🎤 Real-time recognition active!")
            
            # Reset buffers
            self.audio_buffer.clear()
            self.speech_frames = []
            self.is_speech_active = False
            self.silence_counter = 0
            
            # Clear display
            self.text_display.insert(tk.END, "=== REAL-TIME RECOGNITION STARTED ===\n\n")
            self.text_display.see(tk.END)
            
            # Start threads
            audio_thread = threading.Thread(target=self.audio_capture_loop, daemon=True)
            processing_thread = threading.Thread(target=self.audio_processing_loop, daemon=True)
            
            audio_thread.start()
            processing_thread.start()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start listening: {e}")
            self.stop_listening()
    
    def stop_listening(self):
        """Stop real-time speech recognition"""
        self.is_listening = False
        
        # Update GUI
        self.start_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)
        self.calibrate_button.config(state=tk.NORMAL)
        self.status_var.set("⏹️ Recognition stopped")
        self.audio_level_var.set("Audio Level: □□□□□")
        self.vad_status_var.set("🔴 No Speech")
        self.current_text_var.set("...")
        
        # Reset performance metrics
        self.latency_var.set("Latency: -- ms")
        self.processing_time_var.set("Processing: -- ms")
        self.words_per_min_var.set("WPM: --")
        
        self.text_display.insert(tk.END, "\n=== RECOGNITION STOPPED ===\n\n")
        self.text_display.see(tk.END)
    
    def audio_capture_loop(self):
        """Capture audio with VAD (runs in separate thread)"""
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
                    
                    # Enhance audio
                    enhanced_data = self.enhance_audio(data)
                    
                    # Voice Activity Detection
                    try:
                        is_speech = self.vad.is_speech(enhanced_data, self.RATE)
                    except:
                        is_speech = False
                    
                    # Audio level calculation
                    audio_data = np.frombuffer(enhanced_data, dtype=np.int16)
                    volume = np.sqrt(np.mean(audio_data**2))
                    level = min(5, int(volume / 800))
                    level_display = "■" * level + "□" * (5 - level)
                    
                    # Update GUI
                    speech_status = "🟢 Speech Active" if is_speech else "🔴 Listening..."
                    self.root.after(0, lambda l=level_display: self.audio_level_var.set(f"Audio Level: {l}"))
                    self.root.after(0, lambda s=speech_status: self.vad_status_var.set(s))
                    
                    # Manage speech detection state
                    if is_speech:
                        if not self.is_speech_active:
                            # Start of speech - add some padding from buffer
                            padding_frames = min(len(self.audio_buffer), 
                                               int(self.PADDING_DURATION_MS * self.RATE / 1000 / self.CHUNK))
                            self.speech_frames.extend(list(self.audio_buffer)[-padding_frames:])
                        
                        self.is_speech_active = True
                        self.silence_counter = 0
                        self.speech_frames.append(enhanced_data)
                        
                        # Show current processing status
                        self.root.after(0, lambda: self.current_text_var.set("🎤 Recording speech..."))
                        
                    else:
                        if self.is_speech_active:
                            self.silence_counter += 1
                            self.speech_frames.append(enhanced_data)  # Add silence frames too
                            
                            # Check if we should process the accumulated speech
                            silence_duration = self.silence_counter * self.FRAME_DURATION_MS / 1000
                            if silence_duration >= self.SILENCE_THRESHOLD:
                                # End of speech detected - queue for processing
                                if self.speech_frames:
                                    audio_duration = len(self.speech_frames) * self.FRAME_DURATION_MS / 1000
                                    if audio_duration >= self.MIN_AUDIO_LENGTH:
                                        self.processing_queue.put((list(self.speech_frames), time.time()))
                                        self.root.after(0, lambda: self.current_text_var.set("🧠 Processing speech..."))
                                
                                # Reset for next speech segment
                                self.speech_frames = []
                                self.is_speech_active = False
                                self.silence_counter = 0
                    
                    # Keep buffer for padding
                    self.audio_buffer.append(enhanced_data)
                    
                    # Prevent memory overflow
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
        """Process queued audio segments (runs in separate thread)"""
        while self.is_listening or not self.processing_queue.empty():
            try:
                # Get audio segment to process
                try:
                    speech_frames, capture_time = self.processing_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                
                start_processing = time.time()
                
                # Create audio data
                audio_data = b''.join(speech_frames)
                audio_duration = len(speech_frames) * self.FRAME_DURATION_MS / 1000
                
                # Skip very short audio
                if audio_duration < self.MIN_AUDIO_LENGTH:
                    continue
                
                # Process with Whisper
                temp_file_path = None
                try:
                    # Create temporary file
                    temp_fd, temp_file_path = tempfile.mkstemp(suffix=".wav")
                    
                    # Write WAV file
                    with os.fdopen(temp_fd, 'wb') as temp_file:
                        wf = wave.open(temp_file, 'wb')
                        wf.setnchannels(self.CHANNELS)
                        wf.setsampwidth(self.microphone.get_sample_size(self.FORMAT))
                        wf.setframerate(self.RATE)
                        wf.writeframes(audio_data)
                        wf.close()
                    
                    # Transcribe with optimized settings
                    transcribe_options = {
                        "language": "en",
                        "task": "transcribe",
                    }
                    
                    # Add speed optimizations based on mode
                    mode = self.processing_mode_var.get()
                    if mode == "speed":
                        transcribe_options.update({
                            "temperature": 0.0,  # More deterministic
                            "best_of": 1,       # Don't try multiple temperatures
                        })
                    
                    result = self.whisper_model.transcribe(temp_file_path, **transcribe_options)
                    text = result["text"].strip()
                    
                finally:
                    # Clean up temporary file
                    if temp_file_path and os.path.exists(temp_file_path):
                        try:
                            os.unlink(temp_file_path)
                        except:
                            pass
                
                # Calculate performance metrics
                end_processing = time.time()
                processing_time = (end_processing - start_processing) * 1000
                total_latency = (end_processing - capture_time) * 1000
                
                # Update metrics
                self.root.after(0, lambda pt=processing_time: 
                              self.processing_time_var.set(f"Processing: {pt:.0f} ms"))
                self.root.after(0, lambda tl=total_latency: 
                              self.latency_var.set(f"Latency: {tl:.0f} ms"))
                
                # Process recognized text
                if text and len(text) > 1:
                    # Calculate WPM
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
        """Process recognized text with smart formatting"""
        try:
            # Smart text formatting
            formatted_text = self.smart_format_text(text)
            
            if formatted_text:
                # Add to display with timestamp and metrics
                timestamp = time.strftime("%H:%M:%S")
                display_text = f"[{timestamp}] {formatted_text.strip()}\n"
                self.text_display.insert(tk.END, display_text)
                self.text_display.see(tk.END)
                
                # Type into Notepad with smart timing
                self.type_to_notepad(formatted_text)
                
                # Update current text display
                preview = formatted_text.strip()[:100]
                if len(formatted_text.strip()) > 100:
                    preview += "..."
                self.current_text_var.set(f"✅ {preview}")
                
                # Update status
                self.status_var.set(f"🎤 Real-time recognition active - Last: {len(text.split())} words")
            
        except Exception as e:
            print(f"Error processing text: {e}")
            self.current_text_var.set("❌ Text processing error")
    
    def smart_format_text(self, text):
        """Apply smart formatting to recognized text"""
        if not text:
            return ""
        
        # Basic cleaning
        text = text.strip()
        
        # Capitalize first letter
        if text and text[0].islower():
            text = text[0].upper() + text[1:]
        
        # Smart punctuation - add period if missing and text seems complete
        if text and not text.endswith(('.', '!', '?', ':', ';')):
            # Add period for sentences that seem complete
            words = text.split()
            if len(words) >= 3:  # Only for substantial text
                text += "."
        
        # Add space for typing
        text += " "
        
        return text
    
    def type_to_notepad(self, text):
        """Type text with optimized timing"""
        try:
            # Adaptive typing speed based on text length
            typing_delay = max(0.001, min(0.05, len(text) / 1000))
            time.sleep(typing_delay)
            
            # Type the text
            self.keyboard.type(text)
            
        except Exception as e:
            print(f"Typing error: {e}")
    
    def on_closing(self):
        """Handle window closing with cleanup"""
        self.stop_listening()
        
        # Wait a moment for threads to stop
        time.sleep(0.5)
        
        if self.microphone:
            self.microphone.terminate()
        
        if self.notepad_process and self.notepad_process.poll() is None:
            if messagebox.askyesno("Close Notepad", "Close Notepad as well?"):
                try:
                    self.notepad_process.terminate()
                except:
                    pass
        
        self.root.destroy()
    
    def run(self):
        """Run the optimized application"""
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.root.mainloop()

def main():
    """Main function with dependency checking"""
    try:
        app = OptimizedWhisperSpeechToText()
        app.run()
    except Exception as e:
        print(f"Application error: {e}")
        messagebox.showerror("Error", f"Failed to start application: {e}")

if __name__ == "__main__":
    # Check dependencies including new ones
    missing_deps = []
    required_packages = [
        ("whisper", "openai-whisper"),
        ("pyaudio", "pyaudio"),
        ("pynput", "pynput"),
        ("numpy", "numpy"),
        ("webrtcvad", "webrtcvad"),
        ("scipy", "scipy"),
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
    
    main()