import base64
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np

from face_recognition import (
    EXPECTED_SFACE_DIMENSION,
    REQUIRED_MATCHES,
    StateStore,
    UNKNOWN_FACE_KEY,
    alarm_state_for,
    build_template_index,
    capture_face_crop,
    encode_face_photo,
    face_identity_key,
    queue_recognition_event,
    recognize_faces,
    stable_face_keys,
    sync_templates,
)


class StaticSyncClient:
    def __init__(self, response):
        self.response = response
        self.full_requests = []
        self.acknowledged_versions = []

    def get_sync(self, full=False):
        self.full_requests.append(full)
        return self.response

    def acknowledge_sync(self, version):
        self.acknowledged_versions.append(version)


class DisplayNameSyncTests(unittest.TestCase):
    def test_existing_cache_is_migrated_and_full_sync_adds_display_names(self):
        user_id = "510146e5-8b09-45ec-9819-0e6736b9b9b8"
        template_id = "8dd782ae-6aa6-4754-b36d-de0d941e1055"
        embedding = [1.0] + [0.0] * (EXPECTED_SFACE_DIMENSION - 1)

        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "device_state.sqlite3"
            connection = sqlite3.connect(database_path)
            connection.execute(
                "CREATE TABLE templates ("
                "template_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, "
                "embedding_json TEXT NOT NULL, template_version INTEGER NOT NULL)"
            )
            connection.execute(
                "INSERT INTO templates VALUES (?, ?, ?, ?)",
                (template_id, user_id, json.dumps(embedding), 1),
            )
            connection.execute(
                "CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            connection.execute(
                "INSERT INTO metadata VALUES ('sync_version', '10')"
            )
            connection.commit()
            connection.close()

            store = StateStore(database_path)
            try:
                old_template = store.get_templates()[0]
                self.assertEqual(old_template["user_id"], user_id)
                self.assertIsNone(old_template["display_name"])

                client = StaticSyncClient({
                    "full_sync": True,
                    "through_version": 10,
                    "more_available": False,
                    "changes": [{
                        "action": "upsert",
                        "template_id": template_id,
                        "user_id": user_id,
                        "display_name": "Known Visitor",
                        "embedding": embedding,
                        "template_version": 1,
                    }],
                })
                sync_templates(client, store, EXPECTED_SFACE_DIMENSION)

                self.assertEqual(client.full_requests, [True])
                self.assertEqual(client.acknowledged_versions, [10])
                indexed = build_template_index(store)
                self.assertEqual(indexed[0]["display_name"], "Known Visitor")
            finally:
                store.conn.close()


class MultiFaceRecognitionTests(unittest.TestCase):
    def test_classifies_each_face_and_unknown_takes_alarm_priority(self):
        class FakeRecognizer:
            def alignCrop(self, *args):
                return args[-1]

            def feature(self, aligned):
                return aligned

        known_embedding = np.zeros(EXPECTED_SFACE_DIMENSION, dtype=np.float32)
        known_embedding[0] = 1.0
        unknown_embedding = np.zeros(EXPECTED_SFACE_DIMENSION, dtype=np.float32)
        unknown_embedding[1] = 1.0
        templates = [{
            "user_id": "known-user-id",
            "display_name": "Known Visitor",
            "embedding": known_embedding,
        }]

        results = recognize_faces(
            None,
            [known_embedding, unknown_embedding],
            FakeRecognizer(),
            templates,
            0.4,
        )

        self.assertEqual(len(results), 2)
        self.assertEqual(
            [result["identity"] for result in results],
            ["Known Visitor", "UNKNOWN"],
        )

        keys = {
            face_identity_key(result["identity"], result["user_id"])
            for result in results
        }
        stable_keys = stable_face_keys([keys] * REQUIRED_MATCHES)
        self.assertIn(UNKNOWN_FACE_KEY, stable_keys)
        self.assertEqual(alarm_state_for(stable_keys), "UNKNOWN")
        self.assertEqual(
            alarm_state_for({face_identity_key("Known Visitor", "known-user-id")}),
            "KNOWN",
        )

    def test_unknown_photo_is_encoded_and_persisted_with_offline_event(self):
        frame = np.full((80, 80, 3), 127, dtype=np.uint8)
        face = np.array([20, 20, 30, 30, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        photo = encode_face_photo(capture_face_crop(frame, face))
        photo_bytes = base64.b64decode(photo, validate=True)
        self.assertTrue(photo_bytes.startswith(b"\xff\xd8\xff"))

        with tempfile.TemporaryDirectory() as directory:
            store = StateStore(Path(directory) / "device_state.sqlite3")
            try:
                queue_recognition_event(store, None, False, 0.3, photo)
                _, payload_json, _ = store.next_event()
                queued_payload = json.loads(payload_json)
                self.assertEqual(queued_payload["photo_base64"], photo)
                self.assertFalse(queued_payload["recognized"])
            finally:
                store.conn.close()


if __name__ == "__main__":
    unittest.main()
