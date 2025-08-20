"""
Speech-to-Text Handler Module

This module provides speech recognition capabilities using multiple engines
including Whisper, Google Speech Recognition, and Azure Speech Services.
"""

import os
import time
import tempfile
import wave
import numpy as np
from typing import Optional, Dict, Any, Tuple
from pathlib import Path
import threading
from queue import Queue
import pyaudio
import sounddevice as sd
from loguru import logger

from ..utils.config import get_stt_config
from ..utils.logger import get_structured_logger


class AudioRecorder:
    """Handles real-time audio recording from microphone."""
    
    def __init__(self, sample_rate: int = 16000, channels: int = 1, 
                 chunk_size: int = 1024, format_type: int = pyaudio.paInt16):
        """
        Initialize the audio recorder.
        
        Args:
            sample_rate: Audio sample rate in Hz
            channels: Number of audio channels
            chunk_size: Size of audio chunks
            format_type: Audio format type
        """
        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_size = chunk_size
        self.format_type = format_type
        self.audio = pyaudio.PyAudio()
        self.stream = None
        self.is_recording = False
        self.audio_queue = Queue()
        
        # Find default microphone
        self.device_index = self._find_microphone()
        
        logger.info(f"Audio recorder initialized with device {self.device_index}")
    
    def _find_microphone(self) -> int:
        """Find the default microphone device."""
        try:
            # Try to find a working microphone
            for i in range(self.audio.get_device_count()):
                device_info = self.audio.get_device_info_by_index(i)
                if device_info['maxInputChannels'] > 0:
                    logger.info(f"Found microphone: {device_info['name']}")
                    return i
        except Exception as e:
            logger.error(f"Error finding microphone: {e}")
        
        # Fallback to default device
        return self.audio.get_default_input_device_info()['index']
    
    def start_recording(self) -> None:
        """Start recording audio."""
        if self.is_recording:
            logger.warning("Already recording")
            return
        
        try:
            self.stream = self.audio.open(
                format=self.format_type,
                channels=self.channels,
                rate=self.sample_rate,
                input=True,
                input_device_index=self.device_index,
                frames_per_buffer=self.chunk_size,
                stream_callback=self._audio_callback
            )
            
            self.is_recording = True
            self.stream.start_stream()
            logger.info("Audio recording started")
            
        except Exception as e:
            logger.error(f"Error starting audio recording: {e}")
            raise
    
    def stop_recording(self) -> None:
        """Stop recording audio."""
        if not self.is_recording:
            return
        
        try:
            if self.stream:
                self.stream.stop_stream()
                self.stream.close()
                self.stream = None
            
            self.is_recording = False
            logger.info("Audio recording stopped")
            
        except Exception as e:
            logger.error(f"Error stopping audio recording: {e}")
    
    def _audio_callback(self, in_data, frame_count, time_info, status):
        """Callback for audio stream processing."""
        if self.is_recording:
            self.audio_queue.put(in_data)
        return (None, pyaudio.paContinue)
    
    def get_audio_data(self) -> bytes:
        """Get recorded audio data."""
        audio_data = b''
        while not self.audio_queue.empty():
            audio_data += self.audio_queue.get()
        return audio_data
    
    def save_audio_to_file(self, file_path: str) -> None:
        """Save recorded audio to a WAV file."""
        audio_data = self.get_audio_data()
        
        with wave.open(file_path, 'wb') as wf:
            wf.setnchannels(self.channels)
            wf.setsampwidth(self.audio.get_sample_size(self.format_type))
            wf.setframerate(self.sample_rate)
            wf.writeframes(audio_data)
        
        logger.info(f"Audio saved to {file_path}")
    
    def cleanup(self) -> None:
        """Clean up audio resources."""
        self.stop_recording()
        if self.audio:
            self.audio.terminate()


class WhisperSTT:
    """Whisper-based speech-to-text implementation."""
    
    def __init__(self, model: str = "base"):
        """
        Initialize Whisper STT.
        
        Args:
            model: Whisper model size (tiny, base, small, medium, large)
        """
        self.model = model
        self._model = None
        self._load_model()
    
    def _load_model(self) -> None:
        """Load the Whisper model."""
        try:
            import whisper
            self._model = whisper.load_model(self.model)
            logger.info(f"Whisper model {self.model} loaded successfully")
        except ImportError:
            logger.error("Whisper not installed. Install with: pip install openai-whisper")
            raise
        except Exception as e:
            logger.error(f"Error loading Whisper model: {e}")
            raise
    
    def transcribe(self, audio_file: str) -> Tuple[str, float]:
        """
        Transcribe audio file using Whisper.
        
        Args:
            audio_file: Path to audio file
            
        Returns:
            Tuple of (transcribed_text, confidence_score)
        """
        try:
            start_time = time.time()
            
            # Transcribe audio
            result = self._model.transcribe(audio_file)
            transcribed_text = result["text"].strip()
            
            # Calculate confidence (Whisper doesn't provide confidence scores)
            # We'll use a heuristic based on text length and quality
            confidence = self._calculate_confidence(transcribed_text, result)
            
            end_time = time.time()
            processing_time = end_time - start_time
            
            logger.info(f"Whisper transcription completed in {processing_time:.2f}s")
            logger.info(f"Transcribed text: {transcribed_text}")
            
            return transcribed_text, confidence
            
        except Exception as e:
            logger.error(f"Error in Whisper transcription: {e}")
            raise
    
    def _calculate_confidence(self, text: str, result: Dict[str, Any]) -> float:
        """Calculate confidence score for Whisper transcription."""
        if not text:
            return 0.0
        
        # Base confidence on text length and quality
        base_confidence = 0.7
        
        # Adjust based on text length (longer text = higher confidence)
        length_factor = min(len(text) / 50, 1.0)
        
        # Adjust based on language detection confidence
        language_confidence = result.get("language", "en")
        if language_confidence == "en":
            lang_factor = 1.0
        else:
            lang_factor = 0.8
        
        confidence = base_confidence * length_factor * lang_factor
        return min(confidence, 1.0)


class GoogleSTT:
    """Google Speech Recognition implementation."""
    
    def __init__(self, language: str = "en-US", credentials: Optional[str] = None):
        """
        Initialize Google STT.
        
        Args:
            language: Language code for recognition
            credentials: Path to Google credentials file
        """
        self.language = language
        self.credentials = credentials
        self._recognizer = None
        self._load_recognizer()
    
    def _load_recognizer(self) -> None:
        """Load the speech recognizer."""
        try:
            import speech_recognition as sr
            self._recognizer = sr.Recognizer()
            
            if self.credentials:
                # Set up Google Cloud credentials
                os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = self.credentials
            
            logger.info("Google Speech Recognition initialized")
        except ImportError:
            logger.error("SpeechRecognition not installed. Install with: pip install SpeechRecognition")
            raise
        except Exception as e:
            logger.error(f"Error initializing Google STT: {e}")
            raise
    
    def transcribe(self, audio_file: str) -> Tuple[str, float]:
        """
        Transcribe audio file using Google Speech Recognition.
        
        Args:
            audio_file: Path to audio file
            
        Returns:
            Tuple of (transcribed_text, confidence_score)
        """
        try:
            import speech_recognition as sr
            
            start_time = time.time()
            
            with sr.AudioFile(audio_file) as source:
                audio = self._recognizer.record(source)
            
            # Perform recognition
            result = self._recognizer.recognize_google(
                audio, 
                language=self.language,
                show_all=True
            )
            
            if isinstance(result, dict) and 'alternative' in result:
                # Get the best result
                best_result = result['alternative'][0]
                transcribed_text = best_result['transcript']
                confidence = best_result.get('confidence', 0.8)
            else:
                # Fallback for simple string result
                transcribed_text = str(result)
                confidence = 0.8
            
            end_time = time.time()
            processing_time = end_time - start_time
            
            logger.info(f"Google STT transcription completed in {processing_time:.2f}s")
            logger.info(f"Transcribed text: {transcribed_text}")
            
            return transcribed_text, confidence
            
        except sr.UnknownValueError:
            logger.warning("Google STT could not understand audio")
            return "", 0.0
        except sr.RequestError as e:
            logger.error(f"Google STT request failed: {e}")
            raise
        except Exception as e:
            logger.error(f"Error in Google STT transcription: {e}")
            raise


class SpeechHandler:
    """
    Main speech-to-text handler that manages different STT engines.
    
    Provides a unified interface for speech recognition using various
    engines like Whisper, Google Speech Recognition, and Azure.
    """
    
    def __init__(self, engine: str = "whisper"):
        """
        Initialize the speech handler.
        
        Args:
            engine: STT engine to use (whisper, google, azure)
        """
        self.config = get_stt_config()
        self.engine = engine or self.config.engine
        self.logger = get_structured_logger()
        
        # Initialize STT engine
        self._stt_engine = self._initialize_stt_engine()
        
        # Initialize audio recorder
        self.recorder = AudioRecorder(
            sample_rate=self.config.sample_rate,
            chunk_size=self.config.chunk_size
        )
        
        logger.info(f"Speech handler initialized with engine: {self.engine}")
    
    def _initialize_stt_engine(self):
        """Initialize the specified STT engine."""
        if self.engine == "whisper":
            return WhisperSTT(model=self.config.whisper_model)
        elif self.engine == "google":
            return GoogleSTT(
                language=self.config.language,
                credentials=self.config.google_credentials
            )
        elif self.engine == "azure":
            # TODO: Implement Azure Speech Services
            raise NotImplementedError("Azure Speech Services not yet implemented")
        else:
            raise ValueError(f"Unsupported STT engine: {self.engine}")
    
    def listen_and_transcribe(self, timeout: Optional[int] = None) -> Tuple[str, float]:
        """
        Listen for speech and transcribe it.
        
        Args:
            timeout: Recording timeout in seconds
            
        Returns:
            Tuple of (transcribed_text, confidence_score)
        """
        timeout = timeout or self.config.timeout
        
        try:
            # Create temporary audio file
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                temp_audio_file = temp_file.name
            
            # Start recording
            self.recorder.start_recording()
            
            # Record for specified duration
            time.sleep(timeout)
            
            # Stop recording
            self.recorder.stop_recording()
            
            # Save audio to file
            self.recorder.save_audio_to_file(temp_audio_file)
            
            # Transcribe audio
            transcribed_text, confidence = self._stt_engine.transcribe(temp_audio_file)
            
            # Log the recognition event
            self.logger.log_speech_recognition(
                audio_file=temp_audio_file,
                recognized_text=transcribed_text,
                confidence=confidence,
                engine=self.engine
            )
            
            # Clean up temporary file
            os.unlink(temp_audio_file)
            
            return transcribed_text, confidence
            
        except Exception as e:
            logger.error(f"Error in speech recognition: {e}")
            raise
    
    def transcribe_file(self, audio_file: str) -> Tuple[str, float]:
        """
        Transcribe an existing audio file.
        
        Args:
            audio_file: Path to audio file
            
        Returns:
            Tuple of (transcribed_text, confidence_score)
        """
        try:
            transcribed_text, confidence = self._stt_engine.transcribe(audio_file)
            
            # Log the recognition event
            self.logger.log_speech_recognition(
                audio_file=audio_file,
                recognized_text=transcribed_text,
                confidence=confidence,
                engine=self.engine
            )
            
            return transcribed_text, confidence
            
        except Exception as e:
            logger.error(f"Error transcribing file {audio_file}: {e}")
            raise
    
    def get_available_engines(self) -> list:
        """Get list of available STT engines."""
        engines = ["whisper"]
        
        try:
            import speech_recognition
            engines.append("google")
        except ImportError:
            pass
        
        # TODO: Add Azure when implemented
        # engines.append("azure")
        
        return engines
    
    def switch_engine(self, engine: str) -> None:
        """
        Switch to a different STT engine.
        
        Args:
            engine: New STT engine to use
        """
        if engine not in self.get_available_engines():
            raise ValueError(f"Unsupported engine: {engine}")
        
        self.engine = engine
        self._stt_engine = self._initialize_stt_engine()
        logger.info(f"Switched to STT engine: {engine}")
    
    def get_audio_devices(self) -> list:
        """Get list of available audio input devices."""
        devices = []
        try:
            for i in range(self.recorder.audio.get_device_count()):
                device_info = self.recorder.audio.get_device_info_by_index(i)
                if device_info['maxInputChannels'] > 0:
                    devices.append({
                        'index': i,
                        'name': device_info['name'],
                        'channels': device_info['maxInputChannels'],
                        'sample_rate': device_info['defaultSampleRate']
                    })
        except Exception as e:
            logger.error(f"Error getting audio devices: {e}")
        
        return devices
    
    def set_audio_device(self, device_index: int) -> None:
        """
        Set the audio input device.
        
        Args:
            device_index: Index of the audio device to use
        """
        self.recorder.device_index = device_index
        logger.info(f"Set audio device to index: {device_index}")
    
    def cleanup(self) -> None:
        """Clean up resources."""
        self.recorder.cleanup()
        logger.info("Speech handler cleaned up")


# Convenience functions
def create_speech_handler(engine: str = "whisper") -> SpeechHandler:
    """Create a speech handler instance."""
    return SpeechHandler(engine)


def transcribe_audio_file(audio_file: str, engine: str = "whisper") -> Tuple[str, float]:
    """Transcribe an audio file using the specified engine."""
    handler = SpeechHandler(engine)
    try:
        return handler.transcribe_file(audio_file)
    finally:
        handler.cleanup()
