# Dementia Care System Setup Guide

This project is a Streamlit application. There is no separate React frontend or API backend in this repository. Running `app.py` starts the Python backend logic and serves the browser UI at the same time.

## Project Structure

- `app.py` - main integrated Streamlit application.
- `requirements.txt` - root dependency list for the full app.
- `dementia_action/dementia_action/` - action recognition component, YOLOv8 pose model, and LSTM action model.
- `Facial-Recognition-main/Facial-Recognition-main/` - face and voice recognition component.
- `viduni/viduni/` - confusion detection and cognitive check component.

The browser frontend opens at:

```text
http://localhost:8501
```

## Windows Setup

Use Python 3.10 for this project. Some ML and native packages are sensitive to Python version, so avoid Python 3.14 for this repo.

### 1. Open PowerShell

```powershell
cd "D:\dementia_v6\dementia_v6\dementia"
```

### 2. Check Python 3.10

```powershell
py -0p
```

If Python 3.10 is listed, continue. If it is missing, install Python 3.10 from python.org and reopen PowerShell.

### 3. Create the Virtual Environment

```powershell
py -3.10 -m venv .venv
```

### 4. Upgrade Pip

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
```

### 5. Install Dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If `dlib` or `face-recognition` fails on Windows, install the wheel-friendly alternatives first and run the install again:

```powershell
.\.venv\Scripts\python.exe -m pip install dlib-bin webrtcvad-wheels
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 6. Run the Full App

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the URL shown in the terminal, normally:

```text
http://localhost:8501
```

### 7. Stop the App

Press:

```text
Ctrl + C
```

## Windows Git Bash Setup

Use these commands only in Git Bash.

### 1. Go to the Project Folder

```bash
cd /d/dementia_v6/dementia_v6/dementia
```

### 2. Create the Virtual Environment

```bash
py -3.10 -m venv .venv
```

### 3. Activate the Virtual Environment

```bash
source .venv/Scripts/activate
```

### 4. Upgrade Pip

```bash
python -m pip install --upgrade pip setuptools wheel
```

### 5. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

If Windows native dependency installation fails:

```bash
python -m pip install dlib-bin webrtcvad-wheels
python -m pip install -r requirements.txt
```

### 6. Run the Full App

```bash
python -m streamlit run app.py
```

Open:

```text
http://localhost:8501
```

### 7. Stop the App

Press:

```text
Ctrl + C
```

## macOS Setup

Use Python 3.10 or 3.11. Python 3.10 is the safest choice for this project because the app uses several ML and native packages.

### 1. Install System Tools

If Homebrew is not installed, install it first from:

```text
https://brew.sh/
```

Then install build tools:

```bash
brew install python@3.10 cmake pkg-config portaudio
```

### 2. Go to the Project Folder

If the project is on your Desktop, adjust the path as needed:

```bash
cd ~/Desktop/dementia_v6/dementia_v6/dementia
```

### 3. Create the Virtual Environment

```bash
python3.10 -m venv .venv
```

### 4. Activate the Virtual Environment

```bash
source .venv/bin/activate
```

### 5. Upgrade Pip

```bash
python -m pip install --upgrade pip setuptools wheel
```

### 6. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

For Apple Silicon Macs, if TensorFlow does not install or does not load correctly, install the macOS TensorFlow packages inside the same virtual environment:

```bash
python -m pip install tensorflow-macos tensorflow-metal
```

If `pyaudio`, microphone, or audio packages fail, make sure `portaudio` is installed:

```bash
brew install portaudio
python -m pip install -r requirements.txt
```

### 7. Run the Full App

```bash
python -m streamlit run app.py
```

Open:

```text
http://localhost:8501
```

### 8. Stop the App

Press:

```text
Ctrl + C
```

## Running Only the Action Recognition Component

The full project should normally be run through `app.py`. If you only want to test the action recognition component directly, run:

### Windows PowerShell

```powershell
cd "D:\dementia_v6\dementia_v6\dementia\dementia_action\dementia_action"
..\..\.venv\Scripts\python.exe pose.py
```

### Windows Git Bash

```bash
cd /d/dementia_v6/dementia_v6/dementia/dementia_action/dementia_action
../../.venv/Scripts/python.exe pose.py
```

### macOS

```bash
cd ~/Desktop/dementia_v6/dementia_v6/dementia/dementia_action/dementia_action
../../.venv/bin/python pose.py
```

## Feature Notes

The Action Recognition tab uses YOLOv8 pose estimation and an LSTM action model. It now also includes a dementia-focused wandering and restlessness early-warning layer.

The app can still open if TensorFlow is blocked or unavailable, but the Action Recognition tab may show as unavailable until the TensorFlow runtime is fixed.

## Common Problems

### Webcam Not Opening

Make sure no other app is using the camera. Then restart Streamlit and allow camera permission in the browser or operating system.

### Microphone Not Working

Allow microphone permission in the browser and operating system. On macOS, check:

```text
System Settings > Privacy & Security > Microphone
```

### Streamlit Port Already in Use

Run on another port:

```bash
python -m streamlit run app.py --server.port 8502
```

Then open:

```text
http://localhost:8502
```

### TensorFlow or Action Recognition Unavailable

The rest of the app can still run. Use the sidebar to open other features. To fix action recognition, reinstall the environment with Python 3.10 and reinstall dependencies.

### Clean Restart

If the app behaves strangely, stop Streamlit, delete only generated caches, and run again:

```bash
python -m streamlit run app.py
```

Do not delete model files such as:

```text
dementia_action/dementia_action/action_lstm_model.keras
dementia_action/dementia_action/yolov8n-pose.pt
```
