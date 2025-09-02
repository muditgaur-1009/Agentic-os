import queue
import sounddevice as sd
import numpy as np
import threading
import time
from transformers import pipeline  # Assuming you want Hugging Face transcription

# -----------------------------
# GLOBALS
# -----------------------------
audio_queue = queue.Queue()
SAMPLE_RATE = 16000  # Typical for speech models
CHANNELS = 1
DURATION = 5  # seconds to record

# -----------------------------
# AUDIO CALLBACK
# -----------------------------
def callback(indata, frames, time_info, status):
    """
    This is called (from a separate thread) for each audio block.
    We copy indata to avoid referencing a buffer that gets overwritten.
    """
    if status:
        print(status)
    audio_queue.put(indata.copy())  # copy ensures numeric array, no _cffi_backend.buffer

# -----------------------------
# RECORD AND TRANSCRIBE FUNCTION
# -----------------------------
def record_and_transcribe():
    """
    Records audio for DURATION seconds and returns the transcription
    """
    # Start recording
    data = np.empty((0, CHANNELS), dtype=np.float32)  # numeric array
    with sd.InputStream(channels=CHANNELS,
                        samplerate=SAMPLE_RATE,
                        callback=callback):
        print(f"🎤 Recording for {DURATION} seconds...")
        start_time = time.time()
        while time.time() - start_time < DURATION:
            try:
                chunk = audio_queue.get(timeout=0.1)
                # Ensure chunk is numeric array
                chunk_array = np.array(chunk, dtype=np.float32)
                data = np.concatenate((data, chunk_array))
            except queue.Empty:
                continue

    print("✅ Recording finished.")

    # Flatten if multiple channels
    if CHANNELS > 1:
        data = data.mean(axis=1)

    # Convert to list of floats for Hugging Face pipeline
    audio_input = data.flatten().tolist()

    # -----------------------------
    # TRANSCRIPTION
    # -----------------------------
    print("📝 Transcribing audio...")
    transcriber = pipeline("automatic-speech-recognition", model="openai/whisper-small")
    transcription = transcriber(audio_input, chunk_length_s=30)
    return transcription['text']

# -----------------------------
# MAIN FUNCTION
# -----------------------------
def main():
    text = record_and_transcribe()
    print(f"\n🗣 Transcription Result: {text}")

# -----------------------------
# RUN
# -----------------------------
if __name__ == "__main__":
    main()
