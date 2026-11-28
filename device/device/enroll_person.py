"""
Capture a face for a pending backend enrollment.

Run from the device folder after:
1. Registering the device with device_setup.py
2. Creating an enrollment request from the frontend People page

Press SPACE to capture when exactly one face is visible.
Press Q or ESC to cancel.
"""

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import requests
from dotenv import load_dotenv

load_dotenv()

BASE_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
SECRETS_FILE = Path(os.getenv("DEVICE_SECRETS_FILE", "device_secrets.json"))
CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))
YUNET_MODEL = Path(os.getenv("YUNET_MODEL", "models/face_detection_yunet_2023mar.onnx"))
SFACE_MODEL = Path(os.getenv("SFACE_MODEL", "models/face_recognition_sface_2021dec.onnx"))
MODEL_NAME = "SFace"
MODEL_VERSION = "2021dec"
EXPECTED_DIMENSION = 128


def load_secrets():
    if not SECRETS_FILE.exists():
        raise FileNotFoundError(
            f"{SECRETS_FILE} not found. Run device_setup.py first."
        )
    data = json.loads(SECRETS_FILE.read_text(encoding="utf-8"))
    if not data.get("api_key"):
        raise ValueError("device_secrets.json does not contain api_key.")
    return data


def api_request(session, method, path, **kwargs):
    response = session.request(
        method, BASE_URL + path, timeout=(3, 15), **kwargs
    )
    if not response.ok:
        raise RuntimeError(
            f"{method} {path} failed ({response.status_code}): {response.text[:1000]}"
        )
    if response.status_code == 204 or not response.content:
        return None
    return response.json()


def get_pending_enrollments(session):
    items = api_request(session, "GET", "/api/v1/devices/enrollments/pending")
    return items or []


def capture_embedding(detector, recognizer):
    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera index {CAMERA_INDEX}.")

    print("\nCamera opened.")
    print("Position ONE person's face in the camera.")
    print("Press SPACE to capture, or Q/ESC to cancel.\n")

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Camera frame unavailable.")
                continue

            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            detector.setInputSize((width, height))
            _, faces = detector.detect(frame)

            count = 0 if faces is None else len(faces)
            display = frame.copy()

            if count == 1:
                face = faces[0]
                x, y, w, h = face[:4].astype(int)
                cv2.rectangle(display, (x, y), (x + w, y + h), (40, 220, 120), 2)
                label = "ONE FACE - press SPACE to enroll"
                color = (40, 220, 120)
            elif count == 0:
                label = "No face detected"
                color = (0, 190, 255)
            else:
                label = f"{count} faces detected - only one person allowed"
                color = (0, 0, 255)

            cv2.putText(
                display, label, (15, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, color, 2, cv2.LINE_AA
            )
            cv2.imshow("Face enrollment - SPACE capture / Q cancel", display)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                return None
            if key == 32:
                if count != 1:
                    print("Capture rejected: make sure exactly one face is visible.")
                    continue

                face = faces[0]
                aligned = recognizer.alignCrop(frame, face)
                embedding = recognizer.feature(aligned).flatten().astype(np.float32)

                if embedding.size != EXPECTED_DIMENSION:
                    raise RuntimeError(
                        f"SFace produced {embedding.size} values; backend expects "
                        f"{EXPECTED_DIMENSION}. Check that both sides use the same model."
                    )

                norm = float(np.linalg.norm(embedding))
                if norm < 1e-12:
                    raise RuntimeError("Face embedding is invalid (zero vector).")

                embedding = embedding / norm
                return embedding.astype(float).tolist()
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main():
    if not YUNET_MODEL.exists():
        raise FileNotFoundError(f"YuNet model not found: {YUNET_MODEL}")
    if not SFACE_MODEL.exists():
        raise FileNotFoundError(f"SFace model not found: {SFACE_MODEL}")

    secrets = load_secrets()
    session = requests.Session()
    session.headers.update({
        "Authorization": f"Bearer {secrets['api_key']}",
        "Accept": "application/json",
        "Content-Type": "application/json",
    })

    print(f"Backend: {BASE_URL}")
    print("Checking pending enrollment requests...")
    pending = get_pending_enrollments(session)

    if not pending:
        print("\nNo pending enrollment requests for this device.")
        print("Go to the frontend > People > Enroll face, select this device,")
        print("and create an enrollment request before running this script.")
        return

    print("\nPending enrollments:")
    for index, item in enumerate(pending, start=1):
        print(
            f"{index}. Enrollment ID: {item['id']} | "
            f"User ID: {item['user_id']} | Expires: {item.get('expires_at', 'unknown')}"
        )

    if len(pending) == 1:
        selected = pending[0]
        answer = input("\nUse this pending enrollment? [Y/n]: ").strip().lower()
        if answer not in ("", "y", "yes"):
            print("Cancelled.")
            return
    else:
        raw = input(f"\nSelect enrollment number (1-{len(pending)}): ").strip()
        try:
            selected = pending[int(raw) - 1]
        except (ValueError, IndexError):
            print("Invalid selection.")
            return

    print("\nLoading YuNet and SFace models...")
    detector = cv2.FaceDetectorYN_create(
        str(YUNET_MODEL), "", (320, 320), 0.8, 0.3, 5000
    )
    recognizer = cv2.FaceRecognizerSF_create(str(SFACE_MODEL), "")

    embedding = capture_embedding(detector, recognizer)
    if embedding is None:
        print("Enrollment cancelled; no data was submitted.")
        return

    payload = {
        "embedding": embedding,
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
    }

    print("\nSubmitting face template to backend...")
    result = api_request(
        session,
        "POST",
        f"/api/v1/enrollments/{selected['id']}/complete",
        json=payload,
    )
    print("\nSUCCESS: Face enrollment completed.")
    print(f"Template ID: {result.get('template_id')}")
    print(f"Template version: {result.get('template_version')}")
    print("The template is now available for device synchronization.")
    print("Restart face_recognition.py or wait for its next sync cycle.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nCancelled.")
        sys.exit(1)
    except Exception as exc:
        print(f"\nENROLLMENT FAILED: {exc}")
        sys.exit(1)
