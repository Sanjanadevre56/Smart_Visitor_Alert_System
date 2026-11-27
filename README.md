# Smart Visitor Alert System

An AI-based visitor monitoring system that recognizes enrolled people, records unknown visitors, and can alert an administrator by email. Face recognition runs on the PC; a FastAPI backend handles authentication, enrollment, template synchronization, and event storage. A React dashboard provides the administrator interface, and an Arduino UNO controls the buzzer.

## Architecture at a glance

```text
React dashboard ──authenticated API──► FastAPI backend ──► Backend SQLite
                                            ▲
                                            │ device API key
Camera ──► Python device ──events/photos────┘
                │
                ├── local SQLite template cache and offline event queue
                └── serial K / U / N commands ──► Arduino UNO ──► buzzer
```

- Administrators use the dashboard and authenticate with JWT.
- The registered device uses its own API key.
- YuNet detects faces and SFace compares embeddings locally. The configured similarity threshold is `0.400`.
- Unknown-person episodes can include a captured photo and trigger an email through Gmail SMTP.
- If the backend is temporarily unavailable, the device retains pending events locally and retries later.

## Project layout

| Path | Purpose |
|---|---|
| `backend/backend/` | FastAPI application, database, configuration, and backend tests |
| `device/device/` | Python recognition/enrollment programs, model files, and Arduino sketch |
| `frontend/frontend/` | React administrator dashboard |
| `Smart_Visitor_Alert_System.pptx` | System presentation |
| `.github/modernize/assessment/engines/facts/architecture-diagram.md` | Architecture diagrams and component inventory |

More detailed component instructions are in the [backend README](backend/backend/README.md), [device README](device/device/README.md), and [frontend README](frontend/frontend/README.md).

## Requirements

- Windows PowerShell (commands below use Windows paths and syntax)
- Python 3.10 or newer
- Node.js 18.18 or newer
- Arduino IDE and an Arduino UNO
- USB webcam and a USB data cable for the Arduino
- Passive buzzer and jumper wires; a breadboard is optional

## Start the backend

From the project root:

```powershell
Set-Location .\backend\backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Create a local `.env` from `.env.example` only if you do not already have a configured `.env`. Review the example first and replace any credential values with fresh local secrets; do not copy credential-looking values from an example into a shared environment. Set a unique `JWT_SECRET`, `ADMIN_EMAIL`, and `ADMIN_PASSWORD`. For email alerts, configure `SMTP_EMAIL`, `SMTP_PASSWORD` with a Gmail App Password, and the recipient `ADMIN_EMAIL`. Keep these values private; do not paste real credentials into documentation or commit them.

Start the API:

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Useful local endpoints:

- API documentation: <http://127.0.0.1:8000/docs>
- Health check: <http://127.0.0.1:8000/api/v1/health>

The backend creates its initial administrator account from its environment configuration on startup.

## Start the dashboard

In a second PowerShell window, from the project root:

```powershell
Set-Location .\frontend\frontend
npm install
```

Set `VITE_API_BASE_URL` in the frontend `.env` to `http://127.0.0.1:8000/api/v1`, then run:

```powershell
npm run dev
```

Open the local address printed by Vite, usually <http://localhost:5173>. The backend CORS configuration must allow that dashboard origin.

## Set up the device and Arduino

1. In Arduino IDE, open `device\device\face.ino`, select Arduino UNO and its COM port, and upload the sketch.
2. Connect the buzzer signal to Arduino D8 and buzzer ground to GND. Connect the UNO to the PC using a USB data cable. The breadboard is optional.
3. In a third PowerShell window, from the project root:

   ```powershell
   Set-Location .\device\device
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

4. Configure the device `.env`: set `BACKEND_URL` to the backend address and `SERIAL_PORT` to the Arduino COM port shown in Device Manager. Keep `CAMERA_INDEX` and model paths consistent with the connected camera and supplied model files.
5. Provision the device once with `device_setup.py` if it does not already have valid registered credentials. This creates `device_secrets.json`; keep that file private and do not regenerate device credentials unnecessarily.
6. In the dashboard, create a person and an enrollment request for the device. Run `enroll_person.py` to capture and submit that person's face.
7. Start recognition:

   ```powershell
   .\.venv\Scripts\python.exe face_recognition.py
   ```

   Press `Q` in the camera window to exit. Close Arduino Serial Monitor before starting the Python device program so it can access the COM port.

When the backend and device run on different computers, use the backend computer's LAN IP instead of `127.0.0.1` in the device configuration, and allow the API port through the appropriate firewall.

## Recognition and hardware signals

- `K`: a stable known identity; the Arduino plays the known-person buzzer pattern.
- `U`: a stable unknown face; the Arduino plays the unknown-person alarm pattern.
- `N`: stop the buzzer when the alert condition ends.
- Each detected face is evaluated independently, allowing multiple faces in a frame.
- If the backend is offline, recognition and local buzzer behavior can continue; event uploads are queued for retry.

## Tests

Run backend authorization and unknown-event email tests from `backend\backend`:

```powershell
.\.venv\Scripts\python.exe -m unittest test_auth test_unknown_event_email -v
```

Run device tests from `device\device`:

```powershell
.\.venv\Scripts\python.exe -m unittest test_face_recognition -v
```

Build the frontend from `frontend\frontend`:

```powershell
npm run build
```

Automated email tests should mock SMTP; they should not send real messages.

## Security and privacy

- Never commit `.env`, `device_secrets.json`, SQLite databases, or raw face data.
- Use a unique, long JWT secret and a Gmail App Password rather than an account password.
- Keep backend and device API credentials private. CORS settings do not replace authentication.
- This system performs face matching, not liveness detection; do not treat a face match alone as proof of identity for high-security access.
- Use HTTPS, restricted network access, protected backups, and appropriate consent and retention policies before any public or production deployment.
