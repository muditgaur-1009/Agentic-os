import whisper
import pyaudio
import wave
import tempfile
import os
import threading
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import time
import queue
import numpy as np
import webrtcvad
import collections
from scipy import signal

class RealtimeSTTPipeline:
    def __init__(self):
        # Audio configuration
        self.CHUNK = 320  # 20ms at 16kHz
        self.FORMAT = pyaudio.paInt16
        self.CHANNELS = 1
        self.RATE = 16000

        # Real-time VAD settings
        self.VAD_MODE = 2  # 0-3, higher = more aggressive
        self.FRAME_DURATION_MS = 20
        self.PADDING_DURATION_MS = 300  # Add padding before/after speech
        self.SILENCE_THRESHOLD = 1.0  # Seconds of silence before processing
        self.MIN_AUDIO_LENGTH = 0.5  # Minimum audio length to process
        self.MAX_AUDIO_LENGTH = 5.0  # Maximum continuous audio length

        # Components
        self.whisper_model = None
        self.microphone = None
        self.vad = webrtcvad.Vad(self.VAD_MODE)

        # State
        self.is_listening = False
        self.audio_queue = queue.Queue()
        self.processing_queue = queue.Queue()
        self.audio_buffer = collections.deque(maxlen=int(self.RATE * self.MAX_AUDIO_LENGTH / self.CHUNK))
        self.speech_frames = []
        self.is_speech_active = False
        self.silence_counter = 0
        
        # Callback for transcribed text
        self.text_callback = None

        # GUI
        self.root = None
        self.setup_gui()

    def setup_gui(self):
        """Setup the GUI interface"""
        self.root = tk.Tk()
        self.root.title("Real-Time STT Pipeline with VAD")
        self.root.geometry("800x600")

        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(4, weight=1)

        # Title
        title_label = ttk.Label(main_frame, text="Real-Time STT Pipeline with VAD",
                               font=("Arial", 16, "bold"))
        title_label.grid(row=0, column=0, pady=(0, 10))

        # Settings
        settings_frame = ttk.LabelFrame(main_frame, text="Settings", padding="10")
        settings_frame.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        settings_frame.columnconfigure(1, weight=1)

        ttk.Label(settings_frame, text="Whisper Model:").grid(row=0, column=0, sticky=tk.W)
        self.model_var = tk.StringVar(value="base")
        model_combo = ttk.Combobox(settings_frame, textvariable=self.model_var,
                                  values=["tiny", "base", "small", "medium", "large"],
                                  state="readonly", width=15)
        model_combo.grid(row=0, column=1, sticky=tk.W, padx=(5, 0))
        ttk.Button(settings_frame, text="Load Model", command=self.load_model).grid(row=0, column=2, padx=(10, 0))

        ttk.Label(settings_frame, text="VAD Sensitivity:").grid(row=1, column=0, sticky=tk.W)
        self.vad_var = tk.StringVar(value="2")
        vad_combo = ttk.Combobox(settings_frame, textvariable=self.vad_var,
                                values=["0", "1", "2", "3"], state="readonly", width=5)
        vad_combo.grid(row=1, column=1, sticky=tk.W, padx=(5, 0))
        vad_combo.bind("<<ComboboxSelected>>", self.update_vad_mode)

        # Status
        self.model_status_var = tk.StringVar(value="Click 'Load Model' to start")
        model_status_label = ttk.Label(main_frame, textvariable=self.model_status_var,
                                     font=("Arial", 10, "bold"))
        model_status_label.grid(row=2, column=0, pady=(0, 10))

        # Controls
        control_frame = ttk.Frame(main_frame)
        control_frame.grid(row=3, column=0, pady=(0, 15))
        
        self.start_button = ttk.Button(control_frame, text="Start Listening",
                                     command=self.start_listening, state=tk.DISABLED)
        self.start_button.pack(side=tk.LEFT, padx=(0, 10))
        
        self.stop_button = ttk.Button(control_frame, text="Stop Listening",
                                    command=self.stop_listening, state=tk.DISABLED)
        self.stop_button.pack(side=tk.LEFT)

        # Display area
        display_frame = ttk.LabelFrame(main_frame, text="Real-Time Transcription", padding="10")
        display_frame.grid(row=4, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        display_frame.columnconfigure(0, weight=1)
        display_frame.rowconfigure(2, weight=1)

        # Status indicators
        indicators_frame = ttk.Frame(display_frame)
        indicators_frame.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        
        self.audio_level_var = tk.StringVar(value="Audio Level: ■□□□□")
        ttk.Label(indicators_frame, textvariable=self.audio_level_var,
                 font=("Courier", 9)).pack(side=tk.LEFT)
        
        self.vad_status_var = tk.StringVar(value="🔴 No Speech")
        ttk.Label(indicators_frame, textvariable=self.vad_status_var,
                 font=("Arial", 9)).pack(side=tk.LEFT, padx=(20, 0))

        # Current text
        ttk.Label(display_frame, text="Current:", font=("Arial", 9, "bold")).grid(row=1, column=0, sticky=tk.W)
        self.current_text_var = tk.StringVar(value="...")
        current_label = ttk.Label(display_frame, textvariable=self.current_text_var,
                                 font=("Arial", 10), foreground="blue", wraplength=600)
        current_label.grid(row=1, column=0, sticky=(tk.W, tk.E), padx=(60, 0))

        # Text display
        self.text_display = scrolledtext.ScrolledText(display_frame, height=15, wrap=tk.WORD,
                                                     font=("Arial", 10))
        self.text_display.grid(row=2, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Auto-load model
        self.load_model()

    def update_vad_mode(self, event=None):
        """Update VAD sensitivity mode"""
        self.VAD_MODE = int(self.vad_var.get())
        self.vad = webrtcvad.Vad(self.VAD_MODE)

    def load_model(self):
        """Load Whisper model in a separate thread"""
        def load_in_thread():
            try:
                model_size = self.model_var.get()
                self.root.after(0, lambda: self.model_status_var.set(f"Loading {model_size} model..."))
                self.whisper_model = whisper.load_model(model_size)
                self.microphone = pyaudio.PyAudio()
                self.root.after(0, lambda: self.model_status_var.set(f"✅ {model_size.capitalize()} model loaded!"))
                self.root.after(0, lambda: self.start_button.config(state=tk.NORMAL))
            except Exception as e:
                error_msg = f"❌ Error loading model: {str(e)}"
                self.root.after(0, lambda: self.model_status_var.set(error_msg))
                self.root.after(0, lambda: messagebox.showerror("Model Error",
                    f"Failed to load Whisper model.\n\nError: {e}"))
        
        self.start_button.config(state=tk.DISABLED)
        threading.Thread(target=load_in_thread, daemon=True).start()

    def set_text_callback(self, callback):
        """Set callback function to receive transcribed text"""
        self.text_callback = callback

    def enhance_audio(self, audio_data):
        """Enhance audio quality for better transcription"""
        # Convert to float
        audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32)
        
        # Normalize audio
        max_val = np.max(np.abs(audio_np))
        if max_val > 0:
            target_level = 16000
            gain = min(target_level / max_val, 4.0)
            audio_np *= gain
        
        # High-pass filter to remove low-frequency noise
        sos = signal.butter(2, 80, btype='high', fs=self.RATE, output='sos')
        audio_np = signal.sosfilt(sos, audio_np)
        
        # Convert back to int16
        audio_enhanced = np.clip(audio_np, -32768, 32767).astype(np.int16)
        return audio_enhanced.tobytes()

    def start_listening(self):
        """Start real-time audio capture and processing"""
        if not self.whisper_model:
            messagebox.showerror("Error", "Please load a Whisper model first!")
            return
        
        try:
            self.is_listening = True
            self.start_button.config(state=tk.DISABLED)
            self.stop_button.config(state=tk.NORMAL)
            
            # Clear buffers
            self.audio_buffer.clear()
            self.speech_frames = []
            self.is_speech_active = False
            self.silence_counter = 0
            
            # Update UI
            self.model_status_var.set("🎤 Real-time transcription active!")
            self.text_display.insert(tk.END, "=== REAL-TIME TRANSCRIPTION STARTED ===\n\n")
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
        """Stop real-time audio capture and processing"""
        self.is_listening = False
        self.start_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)
        
        # Update UI
        self.model_status_var.set("⏹️ Transcription stopped")
        self.audio_level_var.set("Audio Level: □□□□□")
        self.vad_status_var.set("🔴 No Speech")
        self.current_text_var.set("...")
        self.text_display.insert(tk.END, "\n=== TRANSCRIPTION STOPPED ===\n\n")
        self.text_display.see(tk.END)

    def audio_capture_loop(self):
        """Main audio capture loop"""
        stream = None
        try:
            stream = self.microphone.open(
                format=self.FORMAT,
                channels=self.CHANNELS,
                rate=self.RATE,
                input=True,
                frames_per_buffer=self.CHUNK
            )
            
            while self.is_listening:
                try:
                    # Read audio data
                    data = stream.read(self.CHUNK, exception_on_overflow=False)
                    enhanced_data = self.enhance_audio(data)
                    
                    # VAD check
                    try:
                        is_speech = self.vad.is_speech(enhanced_data, self.RATE)
                    except:
                        is_speech = False
                    
                    # Audio level visualization
                    audio_data = np.frombuffer(enhanced_data, dtype=np.int16)
                    volume = np.sqrt(np.mean(audio_data**2))
                    level = min(5, int(volume / 800))
                    level_display = "■" * level + "□" * (5 - level)
                    
                    # Update UI
                    speech_status = "🟢 Speech Active" if is_speech else "🔴 Listening..."
                    self.root.after(0, lambda l=level_display: self.audio_level_var.set(f"Audio Level: {l}"))
                    self.root.after(0, lambda s=speech_status: self.vad_status_var.set(s))
                    
                    # Speech detection logic
                    if is_speech:
                        if not self.is_speech_active:
                            # Start of speech - add padding from buffer
                            padding_frames = min(
                                len(self.audio_buffer),
                                int(self.PADDING_DURATION_MS * self.RATE / 1000 / self.CHUNK)
                            )
                            self.speech_frames.extend(list(self.audio_buffer)[-padding_frames:])
                        
                        self.is_speech_active = True
                        self.silence_counter = 0
                        self.speech_frames.append(enhanced_data)
                        self.root.after(0, lambda: self.current_text_var.set("🎤 Recording speech..."))
                    
                    else:
                        if self.is_speech_active:
                            # Continue collecting frames during short silence
                            self.silence_counter += 1
                            self.speech_frames.append(enhanced_data)
                            
                            # Check if silence threshold reached
                            silence_duration = self.silence_counter * self.FRAME_DURATION_MS / 1000
                            if silence_duration >= self.SILENCE_THRESHOLD:
                                # End of speech - process if long enough
                                if self.speech_frames:
                                    audio_duration = len(self.speech_frames) * self.FRAME_DURATION_MS / 1000
                                    if audio_duration >= self.MIN_AUDIO_LENGTH:
                                        self.processing_queue.put((list(self.speech_frames), time.time()))
                                        self.root.after(0, lambda: self.current_text_var.set("🧠 Processing speech..."))
                                
                                # Reset for next speech segment
                                self.speech_frames = []
                                self.is_speech_active = False
                                self.silence_counter = 0
                    
                    # Add to circular buffer
                    self.audio_buffer.append(enhanced_data)
                    
                    # Prevent infinite recording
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
            self.root.after(0, lambda: self.model_status_var.set(f"❌ Audio capture error: {e}"))
        finally:
            if stream:
                stream.stop_stream()
                stream.close()

    def audio_processing_loop(self):
        """Process captured audio segments"""
        while self.is_listening or not self.processing_queue.empty():
            try:
                # Get audio segment from queue
                try:
                    speech_frames, capture_time = self.processing_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                
                start_processing = time.time()
                audio_data = b''.join(speech_frames)
                audio_duration = len(speech_frames) * self.FRAME_DURATION_MS / 1000
                
                # Skip if too short
                if audio_duration < self.MIN_AUDIO_LENGTH:
                    continue
                
                # Save to temporary file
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
                    
                    # Transcribe with Whisper
                    transcribe_options = {
                        "language": "en",
                        "task": "transcribe",
                    }
                    result = self.whisper_model.transcribe(temp_file_path, **transcribe_options)
                    text = result["text"].strip()
                    
                finally:
                    # Clean up temp file
                    if temp_file_path and os.path.exists(temp_file_path):
                        try:
                            os.unlink(temp_file_path)
                        except:
                            pass
                
                # Process transcribed text
                end_processing = time.time()
                processing_time = (end_processing - start_processing) * 1000
                total_latency = (end_processing - capture_time) * 1000
                
                if text and len(text) > 1:
                    # Format and display text
                    formatted_text = self.format_text(text)
                    timestamp = time.strftime("%H:%M:%S")
                    display_text = f"[{timestamp}] ({processing_time:.0f}ms): {formatted_text}\n"
                    
                    # Update UI
                    self.root.after(0, lambda: self.text_display.insert(tk.END, display_text))
                    self.root.after(0, lambda: self.text_display.see(tk.END))
                    self.root.after(0, lambda t=formatted_text: self.current_text_var.set(f"✅ {t[:100]}"))
                    
                    # Call callback if set
                    if self.text_callback:
                        self.text_callback(formatted_text)
                else:
                    self.root.after(0, lambda: self.current_text_var.set("..."))
                    
            except Exception as e:
                print(f"Processing error: {e}")
                self.root.after(0, lambda: self.current_text_var.set("❌ Processing error"))
                continue

    def format_text(self, text):
        """Format transcribed text"""
        if not text:
            return ""
        
        text = text.strip()
        
        # Capitalize first letter
        if text and text[0].islower():
            text = text[0].upper() + text[1:]
        
        # Add punctuation if missing
        if text and not text.endswith(('.', '!', '?', ':', ';')):
            words = text.split()
            if len(words) >= 3:
                text += "."
        
        return text

    def on_closing(self):
        """Handle window closing"""
        self.stop_listening()
        time.sleep(0.5)
        if self.microphone:
            self.microphone.terminate()
        self.root.destroy()

    def run(self):
        """Run the application"""
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.root.mainloop()

    def get_transcribed_text(self):
        """Get all transcribed text from the display"""
        return self.text_display.get(1.0, tk.END)

    def clear_display(self):
        """Clear the text display"""
        self.text_display.delete(1.0, tk.END)

# Example usage and integration
def example_text_callback(text):
    """Example callback function that receives transcribed text"""
    print(f"Transcribed: {text}")
    # You can process the text here - send to AI, save to file, etc.

def main():
    """Main function with dependency checking"""
    # Check dependencies
    missing_deps = []
    required_packages = [
        ("whisper", "openai-whisper"),
        ("pyaudio", "pyaudio"),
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
        return
    
    # Create and run the STT pipeline
    stt_pipeline = RealtimeSTTPipeline()
    
    # Set up callback (optional)
    stt_pipeline.set_text_callback(example_text_callback)
    
    # Run the application
    stt_pipeline.run()

if __name__ == "__main__":
    main()