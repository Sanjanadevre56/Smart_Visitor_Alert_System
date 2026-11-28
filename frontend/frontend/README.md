# Sentinel Face Recognition Frontend

React + Vite admin dashboard for the FastAPI Smart Visitor / Face Recognition backend.

## Features
- Administrator login using `POST /api/v1/auth/login`
- Overview dashboard and daily counts
- Recognition event list with known/unknown filters and pagination
- People directory: create, search, edit and deactivate users
- Device list and device registration (shows the generated API key once)
- Responsive dark admin interface

## Requirements
- Node.js 18.18+ (Node 20 LTS recommended)
- The FastAPI backend running at `http://127.0.0.1:8000`

## Run on Windows PowerShell
```powershell
cd frontend
npm install
Copy-Item .env.example .env
npm run dev
```
Open the local URL printed by Vite, normally `http://localhost:5173`.

## Backend CORS
The backend `.env` must allow the Vite origin. Set:
```env
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
```
Restart FastAPI after changing it.

## API URL
The default is `http://127.0.0.1:8000/api/v1`. To change it, edit `.env`:
```env
VITE_API_BASE_URL=http://127.0.0.1:8000/api/v1
```
Restart the Vite dev server after changing environment variables.

## Important notes
- Sign in with the administrator credentials created in the backend.
- This dashboard is an administrator interface. It does not display raw face images or embeddings.
- The backend currently exposes user management and enrollment APIs. This frontend supports creating people, but does not implement the capture workflow for face enrollment because that workflow requires a live capture/device-side process. Use the backend's enrollment endpoints and the device workflow for actual face capture.
- Device API keys are displayed only immediately after registration. Copy and store them securely; the frontend does not persist them.
- The backend's event schema provides device/user IDs but not device names or user display names in event responses, so event table shows IDs.
- This is a local development UI. Add HTTPS, secure session storage, deployment configuration, and production hardening before exposing it publicly.
