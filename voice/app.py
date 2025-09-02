import speech_recognition as sr
import threading
import os

WAKE_WORD = "jarvis"

def command_executor(command: str):
    """Map commands to Python functions"""
    if "open notepad" in command:
        os.system("notepad" if os.name == "nt" else "gedit")
    elif "say hello" in command:
        print("Hello! How can I help?")
    else:
        print(f"Command not recognized: {command}")

def listen_for_commands():
    recognizer = sr.Recognizer()
    mic = sr.Microphone()

    with mic as source:
        recognizer.adjust_for_ambient_noise(source)

    while True:
        try:
            with mic as source:
                print("Listening...")
                audio = recognizer.listen(source)

            text = recognizer.recognize_google(audio).lower()
            print("Heard:", text)

            if WAKE_WORD in text:
                print("Wake word detected! Waiting for command...")
                with mic as source:
                    audio = recognizer.listen(source)
                command = recognizer.recognize_google(audio).lower()
                print("Command:", command)
                command_executor(command)

        except sr.UnknownValueError:
            pass
        except Exception as e:
            print("Error:", e)

def run_in_background():
    t = threading.Thread(target=listen_for_commands, daemon=True)
    t.start()

if __name__ == "__main__":
    run_in_background()
    while True:
        pass  # Keep main program alive
