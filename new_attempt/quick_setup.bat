@echo off
echo 🤖 One-Click Jarvis Setup for Windows
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Python not found! Please install Python from python.org
    pause
    exit /b 1
)

echo ✅ Python found
echo.

REM Create project folder
mkdir jarvis_offline 2>nul
cd jarvis_offline

REM Create virtual environment
echo 📦 Creating virtual environment...
python -m venv venv
call venv\Scripts\activate.bat

REM Install core packages
echo 📥 Installing packages... (this may take a few minutes)
pip install --upgrade pip --quiet
pip install pyaudio --quiet
pip install vosk --quiet
pip install openwakeword --quiet
pip install pyttsx3 --quiet
pip install requests --quiet
pip install numpy --quiet

echo 📁 Creating models directory...
mkdir models 2>nul
cd models

REM Download lightweight Vosk model
echo 📥 Downloading speech recognition model...
curl -L -o vosk-small.zip https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip
tar -xf vosk-small.zip >nul
ren vosk-model-small-en-us-0.15 vosk-model-en-us
del vosk-small.zip
cd ..

REM Download and install Ollama
echo 🧠 Installing Ollama AI...
curl -L -o ollama-windows.exe https://ollama.com/download/ollama-windows-amd64.exe
ollama-windows.exe /S

REM Wait for Ollama to install
timeout /t 3 >nul

echo ✅ Setup complete!
echo.
echo 🚀 NEXT STEPS:
echo 1. Run: start_jarvis.bat
echo 2. Wait for "Listening for 'Hey Jarvis'..." message
echo 3. Say "Hey Jarvis" and ask questions!
echo.
pause