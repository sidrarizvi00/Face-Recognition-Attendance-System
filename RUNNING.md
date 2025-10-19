# Run the app locally (Windows PowerShell)

Prereqs
- Python 3.12 available via `py` launcher
- Browser camera access (for mark attendance)

Setup

```powershell
cd "c:\Users\sk\Desktop\Digital-Facial-Recognisation-Attendance-System-main"
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

Start

```powershell
python app.py
```

The app runs at http://127.0.0.1:5000

Tips
- If you see 404 for background image, ensure `static/images/bg.png` exists.
- If you change Python version, confirm that `mediapipe` supports it.
- To deactivate the virtual env: `deactivate`.
