# Backend changes required for compatibility

These points are based on the supplied OpenAPI specification and the supplied Python code.

## 1. Fix embedding dimension contract

The supplied `enroll_faces.py` uses:
`recognizer.feature(aligned_face).flatten()`

That is the OpenCV SFace feature vector used by this project (128 values). The supplied API's `EmbeddingSubmission.embedding` schema has `minItems: 512` and `maxItems: 512`. The device config also exposes `embedding_dimension`.

If retaining this SFace implementation, update backend validation/config to 128 and ensure templates store 128 floats. Do not pad/truncate vectors.

## 2. Sync pagination

`DeviceSyncResponse` has `more_available`, but the supplied `/api/v1/devices/sync` operation only documents a `full` query parameter. It does not document a cursor or page token. If more than one response is possible, add a `cursor`/`after_version` parameter and return the next cursor, or guarantee a complete result per request.

## 3. Sync action values and fields

`SyncChange` declares an `action` string but no enum. Standardize values, for example:
- `upsert` with `template_id`, `user_id`, `template_version`, `embedding`, `model_name`, `model_version`, `embedding_dimension`
- `delete` with `template_id`, `user_id`, `template_version`

The device code supports `upsert/add/create/update` and `delete/remove/revoke`.

## 4. Recognition event identity

The supplied `RecognitionEventCreate` requires `event_id`, `recognized`, and `event_time`; `user_id` and `similarity` are nullable. It does not accept `device_id` in the JSON body (`additionalProperties: false`). The backend must associate the event with the device identified by the Bearer API key and enforce event_id idempotency to avoid duplicate rows when the device retries after a lost response.

## 5. Device provisioning

The supplied API requires admin Bearer authentication for `/api/v1/devices/register`, and returns `device` plus `api_key`. The one-time `device_setup.py` performs admin login, device registration, and stores the returned device API key locally.
