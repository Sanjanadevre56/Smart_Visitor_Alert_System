import base64
import os
import smtplib
import unittest
import uuid
from unittest.mock import patch

os.environ["DATABASE_URL"] = "sqlite://"
os.environ["CORS_ORIGINS"] = "*"

import main


class UnknownEventEmailTests(unittest.TestCase):
    def setUp(self):
        self.db = main.SessionLocal()
        self.device_key = "test-device-key-" + uuid.uuid4().hex
        self.device = main.Device(
            id=str(uuid.uuid4()),
            device_name="Email test device",
            api_key_hash=main.hash_secret(self.device_key),
            status="active",
        )
        self.db.add(self.device)
        self.db.commit()
        self.event_id = str(uuid.uuid4())
        self.photo_bytes = b"\xff\xd8\xfftest-photo-bytes\xff\xd9"
        self.payload = main.RecognitionEventCreate(
            event_id=self.event_id,
            user_id=None,
            recognized=False,
            similarity=0.2,
            event_time=main.utcnow(),
            photo_base64=base64.b64encode(self.photo_bytes).decode("ascii"),
        )

    def tearDown(self):
        self.db.close()

    def submit(self):
        return main.submit_recognition_event(
            self.payload,
            device=self.device,
            db=self.db,
        )

    def smtp_mock(self):
        smtp = unittest.mock.MagicMock()
        smtp_context = smtp.__enter__.return_value
        return patch("main.smtplib.SMTP", return_value=smtp), smtp_context

    def test_event_upload_stores_photo_and_sends_one_attached_email(self):
        self.submit()
        notification = self.db.get(main.UnknownEventEmail, self.event_id)
        self.assertIsNotNone(notification)
        self.assertEqual(notification.photo_bytes, self.photo_bytes)

        smtp_patch, smtp = self.smtp_mock()
        with patch.object(main, "SMTP_EMAIL", "sender@gmail.com"), \
             patch.object(main, "SMTP_PASSWORD", "test-app-password"), \
             patch.object(main, "ADMIN_EMAIL", "admin@gmail.com"), \
             smtp_patch:
            self.assertTrue(main.deliver_unknown_event_email(self.event_id))
            self.submit()
            self.assertTrue(main.deliver_unknown_event_email(self.event_id))

        smtp.send_message.assert_called_once()
        message = smtp.send_message.call_args.args[0]
        self.assertEqual(
            message["Subject"],
            "Unknown Person Detected - Security Alert",
        )
        self.assertIn(f"Device ID: {self.device.id}", message.get_body().get_content())
        self.assertIn(f"Event ID: {self.event_id}", message.get_body().get_content())
        attachment = next(message.iter_attachments())
        self.assertEqual(attachment.get_content(), self.photo_bytes)
        self.db.refresh(notification)
        self.assertEqual(notification.status, "sent")

    def test_smtp_failure_keeps_event_and_notification_pending_for_retry(self):
        self.submit()
        smtp_patch, smtp = self.smtp_mock()
        smtp.send_message.side_effect = smtplib.SMTPException("temporary SMTP failure")

        with patch.object(main, "SMTP_EMAIL", "sender@gmail.com"), \
             patch.object(main, "SMTP_PASSWORD", "test-app-password"), \
             patch.object(main, "ADMIN_EMAIL", "admin@gmail.com"), \
             smtp_patch:
            self.assertFalse(main.deliver_unknown_event_email(self.event_id))
            notification = self.db.get(main.UnknownEventEmail, self.event_id)
            event = self.db.scalar(
                main.select(main.RecognitionEvent).where(
                    main.RecognitionEvent.event_id == self.event_id
                )
            )
            self.assertEqual(notification.status, "pending")
            self.assertEqual(notification.attempts, 1)
            self.assertIsNotNone(event)

            notification.next_attempt_at = main.utcnow()
            self.db.commit()
            smtp.send_message.side_effect = None
            self.assertTrue(main.deliver_unknown_event_email(self.event_id))
            self.db.refresh(notification)
            self.assertEqual(notification.status, "sent")

    def test_known_event_does_not_queue_an_email(self):
        event_id = str(uuid.uuid4())
        known_payload = main.RecognitionEventCreate(
            event_id=event_id,
            user_id=None,
            recognized=True,
            similarity=0.9,
            event_time=main.utcnow(),
        )
        main.submit_recognition_event(known_payload, self.device, self.db)

        notification = self.db.get(main.UnknownEventEmail, event_id)
        self.assertIsNone(notification)


if __name__ == "__main__":
    unittest.main()
