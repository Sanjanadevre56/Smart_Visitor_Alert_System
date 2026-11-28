"""
One-time device provisioning.

The OpenAPI contract requires an authenticated admin bearer token for
POST /api/v1/devices/register. This script:
  1. Logs in using /api/v1/auth/login
  2. Registers the device using /api/v1/devices/register
  3. Saves device.id and returned api_key to device_secrets.json

Run from the project folder:
  python device_setup.py
"""

import getpass
import json
import os
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()

BASE_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
DEVICE_NAME = os.getenv("DEVICE_NAME", "Smart Visitor Device - PC")
OUTPUT_FILE = Path("device_secrets.json")
TIMEOUT = (3, 10)


def main():
    email = os.getenv("ADMIN_EMAIL") or input("Admin email: ").strip()
    password = os.getenv("ADMIN_PASSWORD") or getpass.getpass("Admin password: ")

    if not email or not password:
        raise SystemExit("Admin email and password are required.")

    session = requests.Session()

    login = session.post(
        f"{BASE_URL}/api/v1/auth/login",
        json={"email": email, "password": password},
        timeout=TIMEOUT,
    )
    login.raise_for_status()
    token_data = login.json()
    access_token = token_data["access_token"]

    session.headers.update({"Authorization": f"Bearer {access_token}"})

    registration = session.post(
        f"{BASE_URL}/api/v1/devices/register",
        json={"device_name": DEVICE_NAME},
        timeout=TIMEOUT,
    )
    registration.raise_for_status()
    result = registration.json()

    device = result["device"]
    secrets_data = {
        "base_url": BASE_URL,
        "device_id": device["id"],
        "device_name": device["device_name"],
        "api_key": result["api_key"],
    }

    OUTPUT_FILE.write_text(json.dumps(secrets_data, indent=2), encoding="utf-8")
    try:
        os.chmod(OUTPUT_FILE, 0o600)
    except OSError:
        pass

    print("\nDevice registered successfully.")
    print(f"Device ID: {device['id']}")
    print(f"Saved credentials to: {OUTPUT_FILE}")
    print("Keep this file private. Do not commit or share it.")
    print("\nNext: configure .env and run python face_recognition.py")


if __name__ == "__main__":
    main()
