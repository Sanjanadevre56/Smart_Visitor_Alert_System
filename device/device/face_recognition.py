"""
Smart Visitor Alert System
PC webcam + OpenCV YuNet/SFace + Arduino UNO + HTTP backend.

Serial commands:
  K\n = known visitor (two short beeps)
  U\n = unknown visitor (repeating alarm pattern)
  N\n = stop buzzer

Backend contract:
  GET  /api/v1/devices/config
  GET  /api/v1/devices/sync?full=true|false
  POST /api/v1/devices/sync/ack
  POST /api/v1/devices/heartbeat
  POST /api/v1/recognition/events

The backend's device API key is provisioned by device_setup.py.
"""

import base64
import json
import os
import queue
import sqlite3
import threading
import time
import uuid
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import requests
import serial
from dotenv import load_dotenv

load_dotenv()

# --------------------------- Configuration ---------------------------

BASE_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
DEVICE_SECRETS_FILE = Path(os.getenv("DEVICE_SECRETS_FILE", "device_secrets.json"))
SERIAL_PORT = os.getenv("SERIAL_PORT", "COM8")
BAUD_RATE = int(os.getenv("BAUD_RATE", "9600"))
CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))

YUNET_MODEL = Path(os.getenv("YUNET_MODEL", "models/face_detection_yunet_2023mar.onnx"))
SFACE_MODEL = Path(os.getenv("SFACE_MODEL", "models/face_recognition_sface_2021dec.onnx"))
LOCAL_DATABASE_FILE = Path(os.getenv("LOCAL_DATABASE_FILE", "face_database.json"))
STATE_DB = Path(os.getenv("STATE_DB", "visitor_device_state.sqlite3"))

DEFAULT_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.40"))
HISTORY_SIZE = int(os.getenv("MAX_FACE_HISTORY", "5"))
REQUIRED_MATCHES = int(os.getenv("REQUIRED_MATCHES", "4"))
HEARTBEAT_SECONDS = int(os.getenv("HEARTBEAT_SECONDS", "30"))
HTTP_TIMEOUT = (2.5, 5.0)
EVENT_RETRY_SECONDS = 3

# SFace FaceRecognizerSF feature() in the supplied project produces 128 floats.
EXPECTED_SFACE_DIMENSION = 128
MODEL_NAME = "SFace"
MODEL_VERSION = "2021dec"
TEMPLATE_DISPLAY_NAME_VERSION = "1"
UNKNOWN_FACE_KEY = ("unknown",)

# --------------------------- Utilities ---------------------------

def utc_now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def load_device_secrets():
    if not DEVICE_SECRETS_FILE.exists():
        raise RuntimeError(
            f"{DEVICE_SECRETS_FILE} not found. Run device_setup.py first "
            "to log in as an admin and register this device."
        )
    data = json.loads(DEVICE_SECRETS_FILE.read_text(encoding="utf-8"))
    if not data.get("device_id") or not data.get("api_key"):
        raise RuntimeError("device_secrets.json must contain device_id and api_key.")
    return data


class BackendClient:
    def __init__(self, base_url, api_key):
        self.base_url = base_url
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        })

    def request(self, method, path, **kwargs):
        response = self.session.request(
            method, self.base_url + path, timeout=HTTP_TIMEOUT, **kwargs
        )
        if response.status_code >= 400:
            body = response.text[:1000]
            raise requests.HTTPError(
                f"{method} {path} returned {response.status_code}: {body}",
                response=response,
            )
        if response.status_code == 204 or not response.content:
            return None
        return response.json()

    def get_config(self):
        return self.request("GET", "/api/v1/devices/config")

    def heartbeat(self):
        return self.request("POST", "/api/v1/devices/heartbeat")

    def get_sync(self, full=False):
        return self.request(
            "GET", "/api/v1/devices/sync",
            params={"full": "true" if full else "false"},
        )

    def acknowledge_sync(self, version):
        return self.request(
            "POST", "/api/v1/devices/sync/ack",
            json={"version": int(version)},
        )

    def submit_event(self, event):
        return self.request("POST", "/api/v1/recognition/events", json=event)


# --------------------------- Local durable state ---------------------------

class StateStore:
    def __init__(self, path):
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock:
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS templates (
                    template_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    template_version INTEGER NOT NULL
                )
            """)
            template_columns = {
                row[1] for row in self.conn.execute("PRAGMA table_info(templates)")
            }
            if "display_name" not in template_columns:
                self.conn.execute("ALTER TABLE templates ADD COLUMN display_name TEXT")
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS pending_events (
                    event_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    next_attempt REAL NOT NULL DEFAULT 0
                )
            """)
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
            """)
            self.conn.commit()

    def get_meta(self, key, default=None):
        with self.lock:
            row = self.conn.execute(
                "SELECT value FROM metadata WHERE key=?", (key,)
            ).fetchone()
        return row[0] if row else default

    def set_meta(self, key, value):
        with self.lock:
            self.conn.execute(
                "INSERT INTO metadata(key,value) VALUES(?,?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, str(value)),
            )
            self.conn.commit()

    def replace_templates(self, templates):
        with self.lock:
            self.conn.execute("DELETE FROM templates")
            self.conn.executemany(
                "INSERT INTO templates(template_id,user_id,display_name,embedding_json,template_version) "
                "VALUES(?,?,?,?,?)",
                [
                    (t["template_id"], t["user_id"], t.get("display_name"),
                     json.dumps(t["embedding"]), int(t["template_version"]))
                    for t in templates
                ],
            )
            self.conn.commit()

    def upsert_template(self, template):
        with self.lock:
            self.conn.execute(
                "INSERT INTO templates(template_id,user_id,display_name,embedding_json,template_version) "
                "VALUES(?,?,?,?,?) ON CONFLICT(template_id) DO UPDATE SET "
                "user_id=excluded.user_id, display_name=excluded.display_name, "
                "embedding_json=excluded.embedding_json, "
                "template_version=excluded.template_version",
                (template["template_id"], template["user_id"],
                 template.get("display_name"),
                 json.dumps(template["embedding"]), int(template["template_version"])),
            )
            self.conn.commit()

    def delete_template(self, template_id):
        with self.lock:
            self.conn.execute("DELETE FROM templates WHERE template_id=?", (template_id,))
            self.conn.commit()

    def get_templates(self):
        with self.lock:
            rows = self.conn.execute(
                "SELECT template_id,user_id,display_name,embedding_json,template_version FROM templates"
            ).fetchall()
        return [
            {"template_id": r[0], "user_id": r[1], "display_name": r[2],
             "embedding": json.loads(r[3]), "template_version": r[4]}
            for r in rows
        ]

    def enqueue_event(self, payload):
        with self.lock:
            self.conn.execute(
                "INSERT OR IGNORE INTO pending_events(event_id,payload_json,created_at) "
                "VALUES(?,?,?)",
                (payload["event_id"], json.dumps(payload), utc_now_iso()),
            )
            self.conn.commit()

    def next_event(self):
        with self.lock:
            row = self.conn.execute(
                "SELECT event_id,payload_json,attempts FROM pending_events "
                "WHERE next_attempt<=? ORDER BY created_at LIMIT 1",
                (time.time(),),
            ).fetchone()
        return row

    def event_failed(self, event_id, attempts):
        delay = min(300, 2 ** min(attempts + 1, 8))
        with self.lock:
            self.conn.execute(
                "UPDATE pending_events SET attempts=?, next_attempt=? WHERE event_id=?",
                (attempts + 1, time.time() + delay, event_id),
            )
            self.conn.commit()

    def event_sent(self, event_id):
        with self.lock:
            self.conn.execute(
                "DELETE FROM pending_events WHERE event_id=?", (event_id,)
            )
            self.conn.commit()


# --------------------------- Face templates ---------------------------

def normalize_embedding(values):
    vector = np.asarray(values, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        raise ValueError("Zero-length face embedding.")
    return vector / norm


def load_local_json_templates():
    """Compatibility fallback for the user's original name-keyed JSON file."""
    if not LOCAL_DATABASE_FILE.exists():
        return []
    try:
        raw = json.loads(LOCAL_DATABASE_FILE.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[WARN] Could not read local face database: {exc}")
        return []

    result = []
    for name, vectors in raw.items():
        for index, values in enumerate(vectors or []):
            try:
                vector = normalize_embedding(values)
                if vector.size != EXPECTED_SFACE_DIMENSION:
                    continue
                result.append({
                    "template_id": f"local:{name}:{index}",
                    "user_id": None,
                    "display_name": name,
                    "embedding": vector,
                })
            except Exception:
                continue
    return result


def build_template_index(store):
    indexed = []
    for item in store.get_templates():
        try:
            vector = normalize_embedding(item["embedding"])
            if vector.size != EXPECTED_SFACE_DIMENSION:
                print(
                    f"[ERROR] Template {item['template_id']} has dimension "
                    f"{vector.size}; this app expects {EXPECTED_SFACE_DIMENSION}."
                )
                continue
            indexed.append({
                "template_id": item["template_id"],
                "user_id": item["user_id"],
                "display_name": item.get("display_name") or item["user_id"][:8],
                "embedding": vector,
            })
        except Exception as exc:
            print(f"[WARN] Skipping invalid backend template: {exc}")

    if not indexed:
        indexed = load_local_json_templates()
        if indexed:
            print(
                "[WARN] Using local face_database.json fallback. "
                "Recognized users from this fallback have no backend user UUID."
            )
    return indexed


# --------------------------- Synchronization ---------------------------

def sync_templates(client, store, expected_dimension):
    if expected_dimension != EXPECTED_SFACE_DIMENSION:
        raise RuntimeError(
            f"Backend reports embedding_dimension={expected_dimension}, but this "
            f"project's SFace model produces {EXPECTED_SFACE_DIMENSION}. "
            "Do not pad/truncate embeddings. Align backend enrollment/config to "
            "128-dimensional SFace embeddings or migrate both sides to the same model."
        )

    full = (
        store.get_meta("sync_version") is None
        or store.get_meta("display_name_sync_version") != TEMPLATE_DISPLAY_NAME_VERSION
    )
    pages = 0
    while True:
        data = client.get_sync(full=full)
        changes = data.get("changes", [])
        through_version = int(data.get("through_version", 0))
        is_full = bool(data.get("full_sync", False))

        if is_full and full:
            # Only apply the initial full-sync result as a complete snapshot if the
            # server indicates that this response contains the complete set.
            if not data.get("more_available", False):
                snapshot = []
                for change in changes:
                    if str(change.get("action", "")).lower() in ("upsert", "add", "create"):
                        emb = change.get("embedding")
                        if emb is not None:
                            snapshot.append({
                                "template_id": change["template_id"],
                                "user_id": change["user_id"],
                                "display_name": change.get("display_name"),
                                "embedding": emb,
                                "template_version": change["template_version"],
                            })
                store.replace_templates(snapshot)
            else:
                # Avoid acknowledging a partial full snapshot. The API must support
                # paging semantics that let us collect all pages before replacing.
                raise RuntimeError(
                    "Backend returned a paginated full sync (more_available=true). "
                    "The current API contract does not document a cursor/page parameter; "
                    "backend team must expose one or guarantee full sync in one response."
                )
        else:
            for change in changes:
                action = str(change.get("action", "")).lower()
                template_id = change.get("template_id")
                if action in ("delete", "remove", "revoke"):
                    store.delete_template(template_id)
                elif action in ("upsert", "add", "create", "update"):
                    embedding = change.get("embedding")
                    if embedding is None:
                        raise RuntimeError(
                            f"Sync change {template_id} has no embedding; cannot update cache."
                        )
                    if len(embedding) != expected_dimension:
                        raise RuntimeError(
                            f"Template {template_id} has {len(embedding)} values; "
                            f"expected {expected_dimension}."
                        )
                    store.upsert_template({
                        "template_id": template_id,
                        "user_id": change["user_id"],
                        "display_name": change.get("display_name"),
                        "embedding": embedding,
                        "template_version": change["template_version"],
                    })
                else:
                    print(f"[WARN] Unknown sync action {action!r}; ignored.")

        if not data.get("more_available", False):
            client.acknowledge_sync(through_version)
            store.set_meta("sync_version", through_version)
            store.set_meta("display_name_sync_version", TEMPLATE_DISPLAY_NAME_VERSION)
            print(f"[SYNC] Acknowledged backend version {through_version}")
            break

        pages += 1
        if pages > 100:
            raise RuntimeError("Sync exceeded safety page limit.")
        # The supplied OpenAPI schema has no explicit cursor parameter. If backend
        # returns more_available, its implementation must define how the next page
        # is selected. Re-requesting the same URL would repeat the same page.
        raise RuntimeError(
            "Backend indicates more_available=true, but the published API contract "
            "does not document a paging cursor. Add a cursor/after_version parameter "
            "or return all changes in one response."
        )


# --------------------------- Event queue worker ---------------------------

def event_worker(client, store, stop_event):
    while not stop_event.is_set():
        row = store.next_event()
        if not row:
            stop_event.wait(0.5)
            continue
        event_id, payload_json, attempts = row
        try:
            client.submit_event(json.loads(payload_json))
            store.event_sent(event_id)
            print(f"[BACKEND] Event uploaded: {event_id}")
        except requests.RequestException as exc:
            store.event_failed(event_id, attempts)
            print(f"[BACKEND] Event upload failed; queued for retry: {exc}")
        except Exception as exc:
            store.event_failed(event_id, attempts)
            print(f"[BACKEND] Unexpected upload error; queued: {exc}")


def queue_recognition_event(
    store, user_id, recognized, similarity, photo_base64=None
):
    payload = {
        "event_id": str(uuid.uuid4()),
        "user_id": user_id,
        "recognized": bool(recognized),
        "similarity": max(0.0, min(1.0, float(similarity))) if similarity is not None else None,
        "event_time": utc_now_iso(),
    }
    if photo_base64:
        payload["photo_base64"] = photo_base64
    store.enqueue_event(payload)
    print(
        f"[EVENT] {'KNOWN' if recognized else 'UNKNOWN'} "
        f"event queued ({payload['event_id']})"
    )


def capture_face_crop(frame, face):
    height, width = frame.shape[:2]
    x, y, face_width, face_height = face[:4].astype(int)
    padding_x = int(face_width * 0.2)
    padding_y = int(face_height * 0.2)
    left = max(0, x - padding_x)
    top = max(0, y - padding_y)
    right = min(width, x + face_width + padding_x)
    bottom = min(height, y + face_height + padding_y)
    crop = frame[top:bottom, left:right]
    if crop.size == 0:
        raise ValueError("Detected face produced an empty photograph crop.")
    return crop.copy()


def encode_face_photo(crop):
    encoded, buffer = cv2.imencode(
        ".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 85]
    )
    if not encoded:
        raise RuntimeError("OpenCV could not encode the captured face photograph.")
    return base64.b64encode(buffer.tobytes()).decode("ascii")


# --------------------------- Recognition ---------------------------

def recognize_face(frame, face, recognizer, templates, threshold):
    aligned = recognizer.alignCrop(frame, face)
    feature = recognizer.feature(aligned).flatten()
    feature = normalize_embedding(feature)

    if not templates:
        return "UNKNOWN", None, -1.0

    best = None
    best_score = -1.0
    for template in templates:
        if template["embedding"].shape != feature.shape:
            continue
        score = float(np.dot(feature, template["embedding"]))
        if score > best_score:
            best_score = score
            best = template

    if best is not None and best_score >= threshold:
        return best.get("display_name") or "KNOWN", best.get("user_id"), best_score
    return "UNKNOWN", None, max(0.0, best_score)


def recognize_faces(frame, faces, recognizer, templates, threshold):
    results = []
    for face in faces:
        identity, user_id, score = recognize_face(
            frame, face, recognizer, templates, threshold
        )
        results.append({
            "face": face,
            "identity": identity,
            "user_id": user_id,
            "score": score,
        })
    return results


def face_identity_key(identity, user_id):
    if identity == "UNKNOWN":
        return UNKNOWN_FACE_KEY
    if user_id:
        return ("user", user_id)
    return ("local", identity)


def stable_face_keys(face_history):
    counts = Counter(key for frame_results in face_history for key in frame_results)
    return {
        key for key, count in counts.items()
        if count >= REQUIRED_MATCHES
    }


def alarm_state_for(face_keys):
    if UNKNOWN_FACE_KEY in face_keys:
        return "UNKNOWN"
    if face_keys:
        return "KNOWN"
    return None


def main():
    if not YUNET_MODEL.exists():
        raise FileNotFoundError(f"YuNet model missing: {YUNET_MODEL}")
    if not SFACE_MODEL.exists():
        raise FileNotFoundError(f"SFace model missing: {SFACE_MODEL}")

    secrets = load_device_secrets()
    client = BackendClient(BASE_URL, secrets["api_key"])
    store = StateStore(STATE_DB)

    # Backend connection/config is required to activate device sync. Recognition
    # and local fallback still operate if the backend becomes unavailable later.
    threshold = DEFAULT_THRESHOLD
    sync_interval = 60
    expected_dimension = EXPECTED_SFACE_DIMENSION
    try:
        config = client.get_config()
        threshold = float(config["recognition_threshold"])
        sync_interval = max(10, int(config["sync_interval_seconds"]))
        expected_dimension = int(config["embedding_dimension"])
        if config.get("model_name") != MODEL_NAME:
            raise RuntimeError(
                f"Backend model_name={config.get('model_name')!r}; "
                f"this device uses {MODEL_NAME!r}."
            )
        if config.get("model_version") != MODEL_VERSION:
            raise RuntimeError(
                f"Backend model_version={config.get('model_version')!r}; "
                f"this device uses {MODEL_VERSION!r}."
            )
        sync_templates(client, store, expected_dimension)
    except requests.RequestException as exc:
        print(f"[WARN] Backend unavailable at startup: {exc}")
        print("[WARN] Continuing with cached templates/local JSON if available.")
    except Exception as exc:
        print(f"[WARN] Backend configuration/sync issue: {exc}")
        print("[WARN] Continuing with cached templates/local JSON if available.")

    templates = build_template_index(store)
    if not templates:
        print("[WARN] No valid face templates loaded. Every detected face will be UNKNOWN.")
    print(f"[INFO] Loaded {len(templates)} face templates; threshold={threshold:.3f}")

    detector = cv2.FaceDetectorYN_create(
        str(YUNET_MODEL), "", (320, 320), 0.8, 0.3, 5000
    )
    recognizer = cv2.FaceRecognizerSF_create(str(SFACE_MODEL), "")

    try:
        arduino = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.1, write_timeout=1)
        time.sleep(2)  # UNO resets when serial port opens.
        arduino.reset_input_buffer()
        print(f"[ARDUINO] Connected on {SERIAL_PORT}")
    except serial.SerialException as exc:
        raise RuntimeError(
            f"Cannot open Arduino on {SERIAL_PORT}. Check Device Manager/port."
        ) from exc

    def send_command(command):
        try:
            arduino.write((command + "\n").encode("ascii"))
            arduino.flush()
            print(f"[ARDUINO] -> {command}")
        except serial.SerialException as exc:
            print(f"[ARDUINO] Serial write failed: {exc}")

    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        arduino.close()
        raise RuntimeError(f"Could not open camera index {CAMERA_INDEX}")

    stop_worker = threading.Event()
    worker = threading.Thread(
        target=event_worker, args=(client, store, stop_worker), daemon=True
    )
    worker.start()

    face_history = deque(maxlen=HISTORY_SIZE)
    active_alarm_state = None
    active_known_keys = set()
    current_status = "NO FACE"
    current_face_count = 0
    current_known_count = 0
    current_unknown_count = 0
    last_unknown_face_crop = None
    last_heartbeat = 0.0
    last_sync = time.monotonic()
    last_backend_warning = 0.0

    print("\nSMART VISITOR ALERT SYSTEM")
    print("Press Q to quit. Unknown alarm repeats while any stable unknown face is visible.")
    print(f"Backend: {BASE_URL}")
    print(f"Device ID: {secrets['device_id']}")

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("[CAMERA] Frame read failed.")
                time.sleep(0.1)
                continue

            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            detector.setInputSize((width, height))
            _, faces = detector.detect(frame)

            if faces is not None and len(faces) > 0:
                results = recognize_faces(
                    frame, faces, recognizer, templates, threshold
                )
                unknown_results = [
                    result for result in results
                    if result["identity"] == "UNKNOWN"
                ]
                if unknown_results:
                    try:
                        last_unknown_face_crop = capture_face_crop(
                            frame, unknown_results[0]["face"]
                        )
                    except (ValueError, RuntimeError, cv2.error) as exc:
                        last_unknown_face_crop = None
                        print(f"[PHOTO] Could not capture unknown face: {exc}")
                frame_results = {}
                for result in results:
                    face = result["face"]
                    identity = result["identity"]
                    user_id = result["user_id"]
                    score = result["score"]
                    key = face_identity_key(identity, user_id)
                    previous = frame_results.get(key)
                    if previous is None or score > previous["score"]:
                        frame_results[key] = result

                    x, y, w, h = face[:4].astype(int)
                    unknown = identity == "UNKNOWN"
                    color = (0, 0, 255) if unknown else (0, 220, 0)
                    label = "UNKNOWN PERSON" if unknown else f"KNOWN: {identity}"
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    cv2.putText(
                        frame, label, (x, max(30, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2
                    )
                    cv2.putText(
                        frame, f"Similarity: {score:.3f}",
                        (x, min(height - 10, y + h + 24)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2
                    )

                face_history.append(frame_results)
                current_face_count = len(results)
                current_unknown_count = sum(
                    result["identity"] == "UNKNOWN" for result in results
                )
                current_known_count = current_face_count - current_unknown_count
                if current_unknown_count and current_known_count:
                    current_status = "MIXED"
                elif current_unknown_count:
                    current_status = "UNKNOWN"
                elif current_known_count:
                    current_status = "KNOWN"
                else:
                    current_status = "NO FACE"

                if len(face_history) == HISTORY_SIZE:
                    stable_keys = stable_face_keys(face_history)
                    stable_known_keys = stable_keys - {UNKNOWN_FACE_KEY}
                    alarm_state = alarm_state_for(stable_keys)
                    recent_results = {}
                    for frame_results in face_history:
                        recent_results.update(frame_results)

                    newly_known = stable_known_keys - active_known_keys
                    for key in newly_known:
                        result = recent_results.get(key)
                        if result is not None:
                            queue_recognition_event(
                                store, result["user_id"], True, result["score"]
                            )

                    if alarm_state == "UNKNOWN":
                        if active_alarm_state != "UNKNOWN":
                            send_command("U")
                            unknown_scores = [
                                result["score"] for key, result in recent_results.items()
                                if key == UNKNOWN_FACE_KEY
                            ]
                            photo_base64 = None
                            if last_unknown_face_crop is not None:
                                try:
                                    photo_base64 = encode_face_photo(last_unknown_face_crop)
                                except (RuntimeError, cv2.error) as exc:
                                    print(f"[PHOTO] Could not encode unknown face: {exc}")
                            queue_recognition_event(
                                store, None, False,
                                max(unknown_scores) if unknown_scores else None,
                                photo_base64,
                            )
                        active_alarm_state = "UNKNOWN"
                    elif alarm_state == "KNOWN":
                        if active_alarm_state != "KNOWN" or newly_known:
                            send_command("K")
                        active_alarm_state = "KNOWN"
                        last_unknown_face_crop = None
                    active_known_keys = stable_known_keys
            else:
                current_status = "NO FACE"
                current_face_count = 0
                current_known_count = 0
                current_unknown_count = 0
                last_unknown_face_crop = None
                face_history.clear()
                active_known_keys.clear()
                if active_alarm_state is not None:
                    send_command("N")
                    active_alarm_state = None

            now = time.monotonic()

            if now - last_heartbeat >= HEARTBEAT_SECONDS:
                try:
                    client.heartbeat()
                    last_heartbeat = now
                except requests.RequestException as exc:
                    if now - last_backend_warning > 15:
                        print(f"[BACKEND] Heartbeat unavailable: {exc}")
                        last_backend_warning = now

            if now - last_sync >= sync_interval:
                try:
                    config = client.get_config()
                    new_threshold = float(config["recognition_threshold"])
                    new_dimension = int(config["embedding_dimension"])
                    if config.get("model_name") != MODEL_NAME or config.get("model_version") != MODEL_VERSION:
                        raise RuntimeError("Backend model name/version does not match local SFace model.")
                    sync_templates(client, store, new_dimension)
                    templates = build_template_index(store)
                    threshold = new_threshold
                    last_sync = now
                    print(f"[SYNC] Templates refreshed: {len(templates)}")
                except Exception as exc:
                    print(f"[SYNC] Failed; will retry: {exc}")
                    last_sync = now - sync_interval + 10

            # HUD
            cv2.rectangle(frame, (10, 10), (500, 115), (25, 25, 25), -1)
            status_color = (
                (0, 0, 255) if current_unknown_count
                else (0, 220, 0) if current_known_count
                else (210, 210, 210)
            )
            cv2.putText(
                frame, "SMART VISITOR ALERT SYSTEM", (20, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2
            )
            cv2.putText(
                frame, f"Status: {current_status}", (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2
            )
            cv2.putText(
                frame,
                f"Faces: {current_face_count} | Known: {current_known_count} | Unknown: {current_unknown_count}",
                (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1
            )
            cv2.imshow("Smart Face Recognition System", frame)

            # Drain Arduino acknowledgements for diagnostics.
            try:
                while arduino.in_waiting:
                    line = arduino.readline().decode("utf-8", errors="ignore").strip()
                    if line:
                        print(f"[ARDUINO] {line}")
            except serial.SerialException:
                pass

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        send_command("N")
        stop_worker.set()
        worker.join(timeout=2)
        camera.release()
        cv2.destroyAllWindows()
        try:
            arduino.close()
        except Exception:
            pass
        print("[SYSTEM] Shutdown complete. Any unuploaded events remain in SQLite.")


if __name__ == "__main__":
    main()
