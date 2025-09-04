        
















import queue
import threading
import pyaudio
from vosk import Model, KaldiRecognizer
import json
class VoskRealtimeASR:
    def __init__(self, model_path="model"):
        self.model = Model(model_path)
        self.recognizer = KaldiRecognizer(self.model, 16000)
        self.audio_queue = queue.Queue()
        self.running = False
    def audio_callback(self, in_data, frame_count, time_info, status):
        self.audio_queue.put(in_data)
        return (None, pyaudio.paContinue)
    def start(self):
        self.running = True
        self.p = pyaudio.PyAudio()
        self.stream = self.p.open(format=pyaudio.paInt16,
                                  channels=1,
                                  rate=16000,
                                  input=True,
                                  frames_per_buffer=8000,
                                  stream_callback=self.audio_callback)
        self.stream.start_stream()
        threading.Thread(target=self.process_audio, daemon=True).start()
    def process_audio(self):
        while self.running:
            data = self.audio_queue.get()
            if self.recognizer.AcceptWaveform(data):
                result = json.loads(self.recognizer.Result())
                print("Result:", result.get("text", ""))
            else:
                partial = json.loads(self.recognizer.PartialResult())
                print("Partial:", partial.get("partial", ""))
    def stop(self):
        self.running = False
        self.stream.stop_stream()
        self.stream.close()
        self.p.terminate()
if __name__ == "__main__":
    asr = VoskRealtimeASR()
    asr.start()
    try:
        while True:
            pass
    except KeyboardInterrupt:
        asr.stop()