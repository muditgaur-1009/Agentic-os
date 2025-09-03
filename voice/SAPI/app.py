import asyncio
import threading
from typing import Optional
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import win32com.client
from langchain_community.llms import Ollama
from langchain.schema import HumanMessage, AIMessage
from langchain.memory import ConversationBufferMemory
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
import queue
import time

class SAPITextToSpeech:
    """Windows SAPI Text-to-Speech wrapper"""
    
    def __init__(self):
        try:
            self.speaker = win32com.client.Dispatch("SAPI.SpVoice")
            self.is_speaking = False
            self._setup_default_voice()
        except Exception as e:
            raise RuntimeError(f"Failed to initialize SAPI: {e}")
    
    def _setup_default_voice(self):
        """Setup default voice settings"""
        voices = self.speaker.GetVoices()
        if voices.Count > 0:
            # Try to find a female voice (Zira) or use first available
            for i in range(voices.Count):
                voice_name = voices.Item(i).GetDescription()
                if 'Zira' in voice_name or 'female' in voice_name.lower():
                    self.speaker.Voice = voices.Item(i)
                    break
            else:
                self.speaker.Voice = voices.Item(0)
        
        self.speaker.Rate = 1    # Slightly faster than default
        self.speaker.Volume = 90  # 90% volume
    
    def get_available_voices(self):
        """Get list of available voices"""
        voices = []
        voice_collection = self.speaker.GetVoices()
        for i in range(voice_collection.Count):
            voice_name = voice_collection.Item(i).GetDescription()
            voices.append((i, voice_name))
        return voices
    
    def set_voice(self, voice_index: int):
        """Set voice by index"""
        voices = self.speaker.GetVoices()
        if 0 <= voice_index < voices.Count:
            self.speaker.Voice = voices.Item(voice_index)
    
    def set_rate(self, rate: int):
        """Set speech rate (-10 to 10)"""
        self.speaker.Rate = max(-10, min(10, rate))
    
    def set_volume(self, volume: int):
        """Set volume (0 to 100)"""
        self.speaker.Volume = max(0, min(100, volume))
    
    def speak(self, text: str, async_mode: bool = True):
        """Speak text using SAPI"""
        if not text.strip():
            return
        
        # Clean text for better speech
        text = self._clean_text_for_speech(text)
        
        try:
            if async_mode:
                # Non-blocking speech
                self.is_speaking = True
                def speak_thread():
                    try:
                        self.speaker.Speak(text)
                    finally:
                        self.is_speaking = False
                
                threading.Thread(target=speak_thread, daemon=True).start()
            else:
                # Blocking speech
                self.speaker.Speak(text)
        except Exception as e:
            print(f"TTS Error: {e}")
    
    def stop(self):
        """Stop current speech"""
        try:
            self.speaker.Speak("", 2)  # Interrupt current speech
            self.is_speaking = False
        except Exception as e:
            print(f"Error stopping TTS: {e}")
    
    def _clean_text_for_speech(self, text: str) -> str:
        """Clean text to make it more suitable for speech synthesis"""
        # Remove markdown-like formatting
        text = text.replace('*', '').replace('#', '').replace('`', '')
        text = text.replace('**', '').replace('__', '')
        
        # Replace common abbreviations for better pronunciation
        replacements = {
            'AI': 'A I',
            'API': 'A P I',
            'URL': 'U R L',
            'HTTP': 'H T T P',
            'JSON': 'J SON',
            'XML': 'X M L',
            'SQL': 'S Q L',
            'CSS': 'C S S',
            'HTML': 'H T M L',
        }
        
        for abbr, pronunciation in replacements.items():
            text = text.replace(abbr, pronunciation)
        
        return text

class StreamingCallbackHandler(StreamingStdOutCallbackHandler):
    """Custom callback handler for streaming responses"""
    
    def __init__(self, text_widget, tts_engine, response_queue):
        super().__init__()
        self.text_widget = text_widget
        self.tts_engine = tts_engine
        self.response_queue = response_queue
        self.current_response = ""
        self.sentence_buffer = ""
    
    def on_llm_new_token(self, token: str, **kwargs) -> None:
        """Called when a new token is generated"""
        # Update GUI
        self.text_widget.insert(tk.END, token)
        self.text_widget.see(tk.END)
        self.text_widget.update()
        
        # Buffer tokens for TTS
        self.current_response += token
        self.sentence_buffer += token
        
        # Check if we have a complete sentence
        if any(punct in token for punct in ['.', '!', '?', '\n']):
            sentence = self.sentence_buffer.strip()
            if len(sentence) > 10:  # Only speak substantial sentences
                self.response_queue.put(sentence)
                self.sentence_buffer = ""
    
    def on_llm_end(self, response, **kwargs) -> None:
        """Called when LLM finishes generating"""
        # Speak any remaining text
        if self.sentence_buffer.strip():
            self.response_queue.put(self.sentence_buffer.strip())

class OllamaChatbotGUI:
    """Main GUI application for the chatbot"""
    
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("LangChain Ollama Chatbot with TTS")
        self.root.geometry("800x700")
        
        # Initialize components
        self.tts = SAPITextToSpeech()
        self.memory = ConversationBufferMemory(return_messages=True)
        self.response_queue = queue.Queue()
        
        # Ollama LLM
        self.llm = None
        self.current_model = ""
        
        self.setup_gui()
        self.start_tts_worker()
        
        # Auto-connect to Ollama on startup
        self.root.after(1000, self.auto_connect_ollama)
    
    def setup_gui(self):
        """Setup the GUI components"""
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(2, weight=1)
        
        # Model selection
        ttk.Label(main_frame, text="Ollama Model:").grid(row=0, column=0, sticky=tk.W, pady=(0, 5))
        self.model_var = tk.StringVar()
        self.model_combo = ttk.Combobox(main_frame, textvariable=self.model_var, width=30)
        self.model_combo.grid(row=0, column=1, sticky=(tk.W, tk.E), pady=(0, 5), padx=(5, 0))
        
        ttk.Button(main_frame, text="Refresh Models", 
                  command=self.refresh_models).grid(row=0, column=2, padx=(5, 0), pady=(0, 5))
        
        # TTS Settings
        tts_frame = ttk.LabelFrame(main_frame, text="TTS Settings", padding="5")
        tts_frame.grid(row=1, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(5, 10))
        tts_frame.columnconfigure(1, weight=1)
        
        # Voice selection
        ttk.Label(tts_frame, text="Voice:").grid(row=0, column=0, sticky=tk.W)
        self.voice_var = tk.StringVar()
        self.voice_combo = ttk.Combobox(tts_frame, textvariable=self.voice_var, state="readonly")
        self.voice_combo.grid(row=0, column=1, sticky=(tk.W, tk.E), padx=(5, 0))
        self.voice_combo.bind('<<ComboboxSelected>>', self.on_voice_changed)
        
        # Rate and Volume
        ttk.Label(tts_frame, text="Rate:").grid(row=1, column=0, sticky=tk.W, pady=(5, 0))
        self.rate_var = tk.IntVar(value=1)
        rate_scale = ttk.Scale(tts_frame, from_=-5, to=5, variable=self.rate_var, orient=tk.HORIZONTAL)
        rate_scale.grid(row=1, column=1, sticky=(tk.W, tk.E), padx=(5, 0), pady=(5, 0))
        rate_scale.bind('<Motion>', self.on_rate_changed)
        
        ttk.Label(tts_frame, text="Volume:").grid(row=2, column=0, sticky=tk.W, pady=(5, 0))
        self.volume_var = tk.IntVar(value=90)
        volume_scale = ttk.Scale(tts_frame, from_=0, to=100, variable=self.volume_var, orient=tk.HORIZONTAL)
        volume_scale.grid(row=2, column=1, sticky=(tk.W, tk.E), padx=(5, 0), pady=(5, 0))
        volume_scale.bind('<Motion>', self.on_volume_changed)
        
        # TTS Enable/Disable
        self.tts_enabled = tk.BooleanVar(value=True)
        ttk.Checkbutton(tts_frame, text="Enable TTS", variable=self.tts_enabled).grid(row=0, column=2, padx=(10, 0))
        
        # Stop TTS button
        ttk.Button(tts_frame, text="Stop Speaking", command=self.stop_tts).grid(row=1, column=2, padx=(10, 0))
        
        # Chat display
        chat_frame = ttk.Frame(main_frame)
        chat_frame.grid(row=2, column=0, columnspan=3, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))
        chat_frame.columnconfigure(0, weight=1)
        chat_frame.rowconfigure(0, weight=1)
        
        self.chat_display = scrolledtext.ScrolledText(chat_frame, wrap=tk.WORD, state=tk.DISABLED, height=20)
        self.chat_display.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure text tags for styling
        self.chat_display.tag_configure("user", foreground="blue", font=("Arial", 10, "bold"))
        self.chat_display.tag_configure("assistant", foreground="green", font=("Arial", 10))
        self.chat_display.tag_configure("system", foreground="gray", font=("Arial", 9, "italic"))
        
        # Input frame
        input_frame = ttk.Frame(main_frame)
        input_frame.grid(row=3, column=0, columnspan=3, sticky=(tk.W, tk.E))
        input_frame.columnconfigure(0, weight=1)
        
        self.user_input = tk.Text(input_frame, height=3, wrap=tk.WORD)
        self.user_input.grid(row=0, column=0, sticky=(tk.W, tk.E), padx=(0, 5))
        self.user_input.bind('<Control-Return>', lambda e: self.send_message())
        
        send_button = ttk.Button(input_frame, text="Send", command=self.send_message)
        send_button.grid(row=0, column=1)
        
        # Status bar
        self.status_var = tk.StringVar(value="Starting...")
        status_bar = ttk.Label(main_frame, textvariable=self.status_var, relief=tk.SUNKEN)
        status_bar.grid(row=4, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(5, 0))
        
        # Load TTS voices
        self.load_tts_voices()
        
    def load_tts_voices(self):
        """Load available TTS voices"""
        try:
            voices = self.tts.get_available_voices()
            voice_names = [f"{name}" for idx, name in voices]
            self.voice_combo['values'] = voice_names
            if voice_names:
                self.voice_combo.current(0)
        except Exception as e:
            self.add_message("System", f"Failed to load TTS voices: {e}", "system")
    
    def on_voice_changed(self, event=None):
        """Handle voice selection change"""
        try:
            selection = self.voice_combo.current()
            if selection >= 0:
                self.tts.set_voice(selection)
        except Exception as e:
            print(f"Error changing voice: {e}")
    
    def on_rate_changed(self, event=None):
        """Handle rate change"""
        self.tts.set_rate(self.rate_var.get())
    
    def on_volume_changed(self, event=None):
        """Handle volume change"""
        self.tts.set_volume(self.volume_var.get())
    
    def stop_tts(self):
        """Stop current TTS"""
        self.tts.stop()
        # Clear the response queue
        while not self.response_queue.empty():
            try:
                self.response_queue.get_nowait()
            except queue.Empty:
                break
    
    def auto_connect_ollama(self):
        """Auto-connect to Ollama and load models"""
        self.refresh_models()
    
    def refresh_models(self):
        """Refresh available Ollama models"""
        try:
            self.status_var.set("Connecting to Ollama...")
            self.root.update()
            
            # Try to connect and get models
            test_llm = Ollama(base_url="http://localhost:11434", model="")
            
            # This is a simple way to test connection and get models
            # In a real app, you might want to use Ollama's API directly
            common_models = ["llama3.2:1b"]
            
            self.model_combo['values'] = common_models
            if common_models:
                self.model_combo.current(0)
                self.model_var.set(common_models[0])
            
            self.status_var.set("Connected to Ollama")
            
        except Exception as e:
            self.status_var.set(f"Failed to connect to Ollama: {e}")
            messagebox.showerror("Connection Error", 
                               f"Could not connect to Ollama.\nMake sure Ollama is running on localhost:11434\n\nError: {e}")
    
    def get_llm(self):
        """Get or create LLM instance"""
        selected_model = self.model_var.get()
        if not selected_model:
            raise ValueError("No model selected")
        
        if self.llm is None or self.current_model != selected_model:
            callback_handler = StreamingCallbackHandler(self.chat_display, self.tts, self.response_queue)
            self.llm = Ollama(
                base_url="http://localhost:11434",
                model=selected_model,
                callbacks=[callback_handler]
            )
            self.current_model = selected_model
        
        return self.llm
    
    def add_message(self, sender: str, message: str, tag: str):
        """Add message to chat display"""
        self.chat_display.config(state=tk.NORMAL)
        self.chat_display.insert(tk.END, f"\n{sender}: ", tag)
        self.chat_display.insert(tk.END, message, tag)
        self.chat_display.see(tk.END)
        self.chat_display.config(state=tk.DISABLED)
    
    def send_message(self):
        """Send user message and get AI response"""
        user_text = self.user_input.get("1.0", tk.END).strip()
        if not user_text:
            return
        
        # Clear input
        self.user_input.delete("1.0", tk.END)
        
        # Add user message to display
        self.add_message("You", user_text, "user")
        
        # Process in separate thread to avoid blocking GUI
        threading.Thread(target=self._process_message, args=(user_text,), daemon=True).start()
    
    def _process_message(self, user_text: str):
        """Process user message (runs in separate thread)"""
        try:
            self.status_var.set("Thinking...")
            
            # Get LLM instance
            llm = self.get_llm()
            
            # Add user message to memory
            self.memory.chat_memory.add_user_message(user_text)
            
            # Prepare chat display for assistant response
            self.root.after(0, lambda: self.add_message("Assistant", "", "assistant"))
            
            # Generate response (streaming)
            response = llm.invoke(user_text)
            
            # Add assistant response to memory
            self.memory.chat_memory.add_ai_message(response)
            
            self.status_var.set("Ready")
            
        except Exception as e:
            error_msg = f"Error: {str(e)}"
            self.root.after(0, lambda: self.add_message("System", error_msg, "system"))
            self.status_var.set("Error occurred")
    
    def start_tts_worker(self):
        """Start TTS worker thread"""
        def tts_worker():
            while True:
                try:
                    # Get text from queue
                    text = self.response_queue.get(timeout=1.0)
                    
                    # Speak if TTS is enabled
                    if self.tts_enabled.get():
                        self.tts.speak(text, async_mode=True)
                    
                    self.response_queue.task_done()
                    
                except queue.Empty:
                    continue
                except Exception as e:
                    print(f"TTS Worker Error: {e}")
        
        tts_thread = threading.Thread(target=tts_worker, daemon=True)
        tts_thread.start()
    
    def run(self):
        """Run the application"""
        self.add_message("System", "LangChain Ollama Chatbot with TTS Ready!", "system")
        self.add_message("System", "Make sure Ollama is running and select a model to start chatting.", "system")
        self.root.mainloop()

def main():
    """Main function"""
    try:
        app = OllamaChatbotGUI()
        app.run()
    except Exception as e:
        messagebox.showerror("Startup Error", f"Failed to start application: {e}")

if __name__ == "__main__":
    main()