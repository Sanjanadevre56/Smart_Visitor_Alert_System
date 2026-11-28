import os
import json
import unittest
import uuid

os.environ["DATABASE_URL"] = "sqlite://"
os.environ["CORS_ORIGINS"] = "*"

from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware

import main


class DeviceAuthorizationTests(unittest.TestCase):
    def setUp(self):
        self.db = main.SessionLocal()
        self.device_key = "dev_test_" + uuid.uuid4().hex
        self.device = main.Device(
            id=str(uuid.uuid4()),
            device_name="Authorization test device",
            api_key_hash=main.hash_secret(self.device_key),
            status="active",
        )
        self.admin = main.Admin(
            id=str(uuid.uuid4()),
            name="Authorization test admin",
            email=f"{uuid.uuid4()}@example.test",
            password_hash="unused",
            role="admin",
            is_active=True,
        )
        self.db.add_all([self.device, self.admin])
        self.db.commit()

    def tearDown(self):
        self.db.close()

    def authenticate(self, token):
        return main.authenticate(
            credentials=HTTPAuthorizationCredentials(
                scheme="Bearer",
                credentials=token,
            ),
            db=self.db,
        )

    def test_device_key_authenticates_only_as_device(self):
        principal = self.authenticate(self.device_key)

        self.assertEqual(principal.kind, "device")
        self.assertEqual(main.require_device(principal), self.device)
        with self.assertRaises(HTTPException) as raised:
            main.require_admin(principal)
        self.assertEqual(raised.exception.status_code, 403)
        self.assertEqual(raised.exception.detail, "Administrator access required")

    def test_invalid_key_is_rejected(self):
        with self.assertRaises(HTTPException) as raised:
            self.authenticate("not-a-registered-device-key")

        self.assertEqual(raised.exception.status_code, 401)

    def test_admin_token_is_rejected_by_device_guard(self):
        token = main.create_token(
            self.admin.id,
            "access",
            main.timedelta(minutes=5),
        )
        principal = self.authenticate(token)

        self.assertEqual(principal.kind, "admin")
        self.assertEqual(main.require_admin(principal), self.admin)
        with self.assertRaises(HTTPException) as raised:
            main.require_device(principal)
        self.assertEqual(raised.exception.status_code, 403)
        self.assertEqual(raised.exception.detail, "Device API key required")

    def test_device_endpoints_require_device_and_admin_routes_stay_protected(self):
        expected_device_routes = {
            ("GET", "/api/v1/devices/config"),
            ("GET", "/api/v1/devices/sync"),
            ("POST", "/api/v1/devices/sync/ack"),
            ("POST", "/api/v1/devices/heartbeat"),
            ("POST", "/api/v1/recognition/events"),
            ("GET", "/api/v1/devices/enrollments/pending"),
        }
        for method, path in expected_device_routes:
            with self.subTest(method=method, path=path):
                route = next(
                    route for route in main.app.routes
                    if getattr(route, "path", None) == path
                    and method in getattr(route, "methods", set())
                )
                calls = {dependency.call for dependency in route.dependant.dependencies}
                self.assertIn(main.require_device, calls)
                self.assertNotIn(main.require_admin, calls)

        for method, path in {
            ("GET", "/api/v1/users"),
            ("GET", "/api/v1/devices"),
            ("POST", "/api/v1/devices/register"),
        }:
            with self.subTest(method=method, path=path):
                route = next(
                    route for route in main.app.routes
                    if getattr(route, "path", None) == path
                    and method in getattr(route, "methods", set())
                )
                calls = {dependency.call for dependency in route.dependant.dependencies}
                self.assertIn(main.require_admin, calls)

    def test_static_device_routes_precede_device_id_route(self):
        routes = main.app.routes
        device_id_route_index = next(
            index for index, route in enumerate(routes)
            if getattr(route, "path", None) == "/api/v1/devices/{device_id}"
        )

        for path in ("/api/v1/devices/config", "/api/v1/devices/sync"):
            with self.subTest(path=path):
                static_route_index = next(
                    index for index, route in enumerate(routes)
                    if getattr(route, "path", None) == path
                    and "GET" in getattr(route, "methods", set())
                )
                self.assertLess(static_route_index, device_id_route_index)

    def test_full_and_incremental_sync_include_person_display_name(self):
        user = main.User(id=str(uuid.uuid4()), name="Known Visitor")
        embedding = [1.0] + [0.0] * 127
        template = main.FaceTemplate(
            id=str(uuid.uuid4()),
            user_id=user.id,
            embedding_json=json.dumps(embedding),
            embedding_dimension=128,
            model_name="SFace",
            model_version="2021dec",
            template_version=1,
            active=True,
        )
        self.db.add_all([user, template])
        self.db.commit()

        full = main.get_device_sync(full=True, device=self.device, db=self.db)
        full_change = next(
            change for change in full["changes"]
            if change["template_id"] == template.id
        )
        self.assertEqual(full_change["display_name"], user.name)

        main.append_sync_change(self.db, "upsert", template)
        self.db.commit()
        incremental = main.get_device_sync(full=False, device=self.device, db=self.db)
        incremental_change = next(
            change for change in incremental["changes"]
            if change["template_id"] == template.id
        )
        self.assertEqual(incremental_change["display_name"], user.name)

    def test_recognition_logs_resolve_multiple_historical_names_and_keep_filters(self):
        first_user = main.User(id=str(uuid.uuid4()), name="Sanjana Devre")
        second_user = main.User(id=str(uuid.uuid4()), name="Other Known Visitor")
        now = main.utcnow()
        first_event = main.RecognitionEvent(
            event_id=str(uuid.uuid4()),
            device_id=self.device.id,
            user_id=first_user.id,
            recognized=True,
            similarity=0.91,
            status="recognized",
            event_time=now - main.timedelta(days=30),
        )
        second_event = main.RecognitionEvent(
            event_id=str(uuid.uuid4()),
            device_id=self.device.id,
            user_id=second_user.id,
            recognized=True,
            similarity=0.88,
            status="recognized",
            event_time=now - main.timedelta(days=1),
        )
        unknown_event = main.RecognitionEvent(
            event_id=str(uuid.uuid4()),
            device_id=self.device.id,
            user_id=None,
            recognized=False,
            similarity=0.2,
            status="unknown",
            event_time=now,
        )
        unnamed_event = main.RecognitionEvent(
            event_id=str(uuid.uuid4()),
            device_id=self.device.id,
            user_id=None,
            recognized=True,
            similarity=0.8,
            status="recognized",
            event_time=now - main.timedelta(hours=1),
        )
        self.db.add_all([
            first_user, second_user, first_event, second_event,
            unknown_event, unnamed_event,
        ])
        self.db.commit()

        listing = main.list_recognition_events(
            limit=50, offset=0, db=self.db, _=self.admin
        )
        by_event_id = {item["event_id"]: item for item in listing["items"]}
        self.assertEqual(by_event_id[first_event.event_id]["display_name"], "Sanjana Devre")
        self.assertEqual(by_event_id[second_event.event_id]["display_name"], "Other Known Visitor")
        self.assertEqual(by_event_id[first_event.event_id]["user_id"], first_user.id)
        self.assertIsNone(by_event_id[unknown_event.event_id]["display_name"])
        self.assertIsNone(by_event_id[unnamed_event.event_id]["display_name"])

        known = main.list_recognition_events(
            recognized=True, limit=50, offset=0, db=self.db, _=self.admin
        )
        unknown = main.list_recognition_events(
            recognized=False, limit=50, offset=0, db=self.db, _=self.admin
        )
        self.assertEqual(known["total"], 3)
        self.assertEqual(unknown["total"], 1)
        self.assertTrue(all(item["recognized"] for item in known["items"]))
        self.assertTrue(all(not item["recognized"] for item in unknown["items"]))

        detail = main.get_recognition_event(
            first_event.id, db=self.db, _=self.admin
        )
        self.assertEqual(detail["display_name"], "Sanjana Devre")

    def test_wildcard_cors_disables_credentials(self):
        cors = next(
            middleware for middleware in main.app.user_middleware
            if middleware.cls is CORSMiddleware
        )

        self.assertEqual(cors.kwargs["allow_origins"], ["*"])
        self.assertFalse(cors.kwargs["allow_credentials"])


if __name__ == "__main__":
    unittest.main()
