import asyncio
import json
import os
import threading
import time
from typing import AsyncGenerator

import numpy as np
import pyaudio
import torch
import vosk
from openwakeword.model import Model
from TTS.api import TTS

from pipecat.frames.frames import (
    AudioRawFrame,
    EndFrame,
    Frame,
    LLMMessagesFrame,
    TextFrame,
    TranscriptionFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_response import LLMUserResponseAggregator, LLMAssistantResponseAggregator
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.ai_services import LLMService
from pipecat.vad.silero import SileroVADAnalyzer

class OllamaLLMService(LLMService):
    """Custom Ollama LLM service for Pipecat"""
    
    def __init__(self, model="llama2", base_url="http://localhost:11434"):
        super().__init__()
        self.model = model
        self.base_url = base_url
        
    async def _process_context(self, context):
        try:
            import requests
            
            # Get the last user message
            messages = context.get_messages()
            if not messages:
                return
                
            user_message = messages[-1]["content"]
            
            # Call Ollama API
            response = requests.post(f"{self.base_url}/api/generate", json={
                "model": self.model,
                "prompt": user_message,
                "stream": False
            })
            
            if response.status_code == 200:
                result = response.json()
                ai_response = result.get("response", "I couldn't process that.")
                
                # Send response frame
                await self.push_frame(TextFrame(ai_response))
                
        except Exception as e:
            print(f"Ollama LLM error: {e}")
            await self.push_frame(TextFrame("Sorry, I encountered an error."))

class VoskSTTProcessor(FrameProcessor):
    """Vosk Speech-to-Text Processor"""
    
    def __init__(self, model_path="models/vosk-model-en-us"):
        super().__init__()
        
        if not os.path.exists(model_path):
            raise ValueError(f"Vosk model not found at {model_path}")
            
        self.model = vosk.Model(model_path)
        self.rec = vosk.KaldiRecognizer(self.model, 16000)
        
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        
        if isinstance(frame, AudioRawFrame):
            # Process audio with Vosk
            if self.rec.AcceptWaveform(frame.audio):
                result = json.loads(self.rec.Result())
                if result.get("text"):
                    await self.push_frame(TranscriptionFrame(result["text"], "", 0))
            else:
                result = json.loads(self.rec.PartialResult())
                if result.get("partial"):
                    # Optional: handle partial results
                    pass

class CoquiTTSProcessor(FrameProcessor):
    """Coqui TTS Processor"""
    
    def __init__(self):
        super().__init__()
        # Initialize Coqui TTS with a good English model
        self.tts = TTS("tts_models/en/ljspeech/tacotron2-DDC_ph")
        
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        
        if isinstance(frame, TextFrame):
            try:
                # Generate speech
                audio_path = "/tmp/tts_output.wav"
                self.tts.tts_to_file(text=frame.text, file_path=audio_path)
                
                # Read generated audio
                import wave
                with wave.open(audio_path, 'rb') as wf:
                    audio_data = wf.readframes(wf.getnframes())
                    
                # Convert to AudioRawFrame
                audio_array = np.frombuffer(audio_data, dtype=np.int16)
                await self.push_frame(AudioRawFrame(audio_array.tobytes(), 16000, 1))
                
                # Clean up
                os.remove(audio_path)
                
            except Exception as e:
                print(f"TTS error: {e}")

class WakeWordDetector:
    """OpenWakeWord detector running in separate thread"""
    
    def __init__(self, callback):
        self.callback = callback
        self.model = Model(wakeword_models=["hey_jarvis"], inference_framework="tflite")
        self.running = False
        
    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._listen_loop)
        self.thread.daemon = True
        self.thread.start()
        
    def stop(self):
        self.running = False
        
    def _listen_loop(self):
        # Audio setup
        pa = pyaudio.PyAudio()
        stream = pa.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=16000,
            input=True,
            frames_per_buffer=1280  # 80ms chunks
        )
        
        print("🎤 Listening for 'Hey Jarvis'...")
        
        try:
            while self.running:
                audio_data = stream.read(1280, exception_on_overflow=False)
                audio_array = np.frombuffer(audio_data, dtype=np.int16)
                
                # Normalize audio
                audio_float = audio_array.astype(np.float32) / 32768.0
                
                # Check for wake word
                prediction = self.model.predict(audio_float)
                
                # If wake word detected
                if prediction["hey_jarvis"] > 0.5:  # Confidence threshold
                    print("🎯 Wake word detected!")
                    self.callback()
                    time.sleep(2)  # Prevent multiple triggers
                    
        except Exception as e:
            print(f"Wake word detection error: {e}")
        finally:
            stream.close()
            pa.terminate()

class JarvisAssistant:
    """Main Jarvis Assistant class"""
    
    def __init__(self):
        self.pipeline = None
        self.wake_detector = None
        self.listening = False
        
    async def setup_pipeline(self):
        """Setup the Pipecat conversation pipeline"""
        
        # Initialize processors
        stt_processor = VoskSTTProcessor()
        llm_service = OllamaLLMService()
        tts_processor = CoquiTTSProcessor()
        
        # Aggregators for managing conversation flow
        user_response = LLMUserResponseAggregator()
        assistant_response = LLMAssistantResponseAggregator()
        
        # VAD for detecting speech
        vad_analyzer = SileroVADAnalyzer()
        
        # Create pipeline
        self.pipeline = Pipeline([
            stt_processor,           # Speech to text
            user_response,           # Aggregate user input
            llm_service,            # Process with LLM
            assistant_response,      # Aggregate AI response
            tts_processor           # Text to speech
        ])
        
    async def start_conversation(self):
        """Start a conversation session"""
        if not self.listening:
            self.listening = True
            print("🎙️ Listening for your command...")
            
            # Create pipeline task
            task = PipelineTask(self.pipeline, PipelineParams(
                allow_interruptions=True,
                enable_metrics=False
            ))
            
            # Run pipeline
            runner = PipelineRunner()
            await runner.run(task)
            
            self.listening = False
            print("✅ Conversation ended. Waiting for wake word...")
            
    def on_wake_word_detected(self):
        """Callback when wake word is detected"""
        if not self.listening:
            # Start conversation in async context
            asyncio.create_task(self.start_conversation())
            
    async def run(self):
        """Main run method"""
        print("🤖 Initializing Offline Jarvis...")
        
        # Setup pipeline
        await self.setup_pipeline()
        
        # Start wake word detection
        self.wake_detector = WakeWordDetector(self.on_wake_word_detected)
        self.wake_detector.start()
        
        print("✅ Jarvis is ready!")
        print("💡 Say 'Hey Jarvis' to activate")
        
        try:
            # Keep running
            while True:
                await asyncio.sleep(1)
        except KeyboardInterrupt:
            print("\n👋 Shutting down Jarvis...")
            if self.wake_detector:
                self.wake_detector.stop()

class AudioInput:
    """Audio input handler for the pipeline"""
    
    def __init__(self):
        self.pa = pyaudio.PyAudio()
        self.stream = None
        
    async def start_stream(self) -> AsyncGenerator[AudioRawFrame, None]:
        """Start audio input stream"""
        self.stream = self.pa.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=16000,
            input=True,
            frames_per_buffer=1024
        )
        
        try:
            while True:
                audio_data = self.stream.read(1024, exception_on_overflow=False)
                yield AudioRawFrame(audio_data, 16000, 1)
        except Exception as e:
            print(f"Audio input error: {e}")
        finally:
            if self.stream:
                self.stream.close()
                
    def stop(self):
        if self.stream:
            self.stream.close()
        self.pa.terminate()

async def main():
    """Main entry point"""
    
    # Check if Ollama is running
    try:
        import requests
        response = requests.get("http://localhost:11434/api/tags")
        if response.status_code != 200:
            print("❌ Ollama is not running. Please start it with: ollama serve")
            return
        print("✅ Ollama is running")
    except:
        print("❌ Cannot connect to Ollama. Please install and start it.")
        return
    
    # Initialize and run Jarvis
    jarvis = JarvisAssistant()
    await jarvis.run()

if __name__ == "__main__":
    # Run the assistant
    asyncio.run(main())