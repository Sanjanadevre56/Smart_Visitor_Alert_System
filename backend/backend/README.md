# FastAPI Face Recognition Backend

This backend implements the endpoints from the OpenAPI specification supplied with the project, including admin authentication, user CRUD, device registration, face enrollment, device sync, recognition event logging, and dashboard statistics.

## 1. Important compatibility decision

Your supplied PC recognition/enrollment code uses OpenCV SFace and its feature vector is 128 values. The supplied API document previously required 512 values. This backend intentionally defaults to **128**:

```env
EMBEDDING_DIMENSION=128
MODEL_NAME=SFace
MODEL_VERSION=2021dec
```

Use the same model and dimensions in:
- `enroll_faces.py`
- `face_recognition.py`
- backend `.env`
- any stored face template

Never pad or truncate an embedding to force compatibility. If your actual `enroll_faces.py` model produces a different dimension, inspect its output and set the backend and device to that same model/dimension consistently.

## 2. Install

Python 3.10+ recommended.

```bash
python -m venv .venv
```

Windows:
```powershell
.venv\Scripts\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and change:
- `JWT_SECRET` to a long random secret (32+ characters)
- `ADMIN_EMAIL`
- `ADMIN_PASSWORD`
- `SMTP_EMAIL` to the Gmail account used to send alerts
- `SMTP_PASSWORD` to that account's Gmail App Password

Do not commit `.env` or the SQLite database to Git.

Unknown-person events include a cropped JPEG in the authenticated device event
upload. The backend stores it with a durable email outbox record and sends an
alert to `ADMIN_EMAIL` using Gmail SMTP STARTTLS on port 587. Failed deliveries
remain pending and are retried; repeated uploads with the same event ID do not
create a second notification.

To configure Gmail, enable 2-Step Verification on the sender account, create an
App Password for this application, and place it in `SMTP_PASSWORD`. Do not use
the account's regular password.

## 3. Start backend

From the repository root in Windows PowerShell, start the backend from its own
folder and use its virtual-environment interpreter:

```powershell
Set-Location .\backend\backend
.\.venv\Scripts\python.exe -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Relative SQLite `DATABASE_URL` values are resolved from this backend module's
folder, so starting Uvicorn from a different working directory will still use
the same database file.

`CORS_ORIGINS=*` permits browser requests from any origin and disables
credentialed CORS. API bearer-token authentication is still required; CORS
does not authenticate devices or affect Python device requests.

Run the backend authorization regression tests from this folder:

```powershell
.\.venv\Scripts\python.exe -m unittest test_auth -v
```

Open:
- Swagger UI: http://127.0.0.1:8000/docs
- OpenAPI JSON: http://127.0.0.1:8000/openapi.json
- Health: http://127.0.0.1:8000/api/v1/health

The first startup creates the initial admin account using `.env`.

## 4. Connect your Python/Arduino device

In the device project's `.env`:

```env
BACKEND_URL=http://127.0.0.1:8000
```

Then run the device provisioning script:

```bash
python device_setup.py
```

It logs in as admin and calls:
`POST /api/v1/devices/register`

It saves the one-time returned device API key in `device_secrets.json`. The device sends this key as a Bearer token for heartbeat, config, sync and recognition event endpoints.

Then run:
```bash
python face_recognition.py
```

The PC and backend must be on the same machine for `127.0.0.1` to work. If they are on different computers, set `BACKEND_URL` to the backend machine's LAN IP, and configure firewall/CORS as needed.

## 5. Main API workflow

1. Admin login: `POST /api/v1/auth/login`
2. Admin creates a person: `POST /api/v1/users`
3. Admin registers a device: `POST /api/v1/devices/register`
4. Admin creates enrollment: `POST /api/v1/enrollments`
5. Device polls pending enrollment: `GET /api/v1/devices/enrollments/pending`
6. Device captures face embedding and completes: `POST /api/v1/enrollments/{id}/complete`
7. Device gets templates: `GET /api/v1/devices/sync?full=true`
8. Device acknowledges version: `POST /api/v1/devices/sync/ack`
9. Device submits recognition: `POST /api/v1/recognition/events`
10. Dashboard reads stats and recent events.

## 6. Endpoint summary

### Authentication
- `POST /api/v1/auth/login`
- `POST /api/v1/auth/refresh`
- `POST /api/v1/auth/logout`
- `GET /api/v1/auth/me`

### Users
- `POST /api/v1/users`
- `GET /api/v1/users`
- `GET /api/v1/users/{user_id}`
- `PATCH /api/v1/users/{user_id}`
- `DELETE /api/v1/users/{user_id}` (soft delete)

### Enrollments
- `POST /api/v1/enrollments`
- `GET /api/v1/enrollments/{enrollment_id}`
- `POST /api/v1/enrollments/{enrollment_id}/complete`

### Devices
- `POST /api/v1/devices/register`
- `GET /api/v1/devices`
- `GET /api/v1/devices/{device_id}`
- `POST /api/v1/devices/heartbeat`
- `GET /api/v1/devices/config`
- `GET /api/v1/devices/enrollments/pending`
- `GET /api/v1/devices/sync`
- `POST /api/v1/devices/sync/ack`

### Recognition and dashboard
- `POST /api/v1/recognition/events`
- `GET /api/v1/recognition/logs`
- `GET /api/v1/recognition/logs/{event_row_id}`
- `GET /api/v1/dashboard/stats`
- `GET /api/v1/dashboard/recent-events`

## 7. Device sync behavior

Full sync returns the complete active template snapshot in one response (`more_available=false`). Incremental sync returns all changes newer than the device's `last_ack_version` in one response. This avoids the undocumented paging/cursor problem in the original API contract.

The backend uses monotonically increasing sync change versions. When a user is soft-deleted, its templates are deactivated and delete changes are published.

Template upserts include the registered user's `display_name` so devices can show a person's name instead of a UUID prefix.

## 8. Security notes

- Device API keys are random and only their SHA-256 hashes are stored in the database. The raw key is returned once at registration.
- Admin passwords use Argon2 hashing.
- Access/refresh JWTs are signed using `JWT_SECRET`.
- Refresh tokens are rotated and can be revoked on logout.
- Recognition event IDs are idempotent per device, so retries do not create duplicate rows.
- This is a development-ready baseline, not a substitute for production hardening. For deployment, use HTTPS, PostgreSQL, secret management, backups, rate limiting, audit logging, and restricted network access.
