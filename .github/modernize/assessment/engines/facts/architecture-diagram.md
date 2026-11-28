# Architecture Diagram

The Smart Visitor Alert System combines a React dashboard, FastAPI service, local Python face-recognition device, Arduino alarm, and SQLite persistence. Unknown-person episodes are recorded and may trigger Gmail alerts with a captured JPEG.

## Application Architecture

<!-- mermaid-checked: no \n, no em-dash/en-dash, no {} in labels, subgraphs are id["label"], arrows are -->|"label"|, all subgraphs closed by end, ids unique -->
```mermaid
flowchart TD
    subgraph Client["Client and Device Layer"]
        Browser["React dashboard"]
        Device["Python device runtime"]
        Camera["USB webcam"]
        Arduino["Arduino UNO and buzzer"]
    end
    subgraph App["API and Recognition"]
        API["FastAPI REST API"]
        Auth["JWT admin and device key auth"]
        Vision["YuNet and SFace recognition"]
    end
    subgraph Data["Data Stores"]
        BackendDB[("Backend SQLite")]
        DeviceDB[("Device SQLite cache and queue")]
    end
    subgraph External["External Services"]
        Gmail["Gmail SMTP STARTTLS"]
    end

    Browser -->|"admin API requests"| API
    Device -->|"device key requests"| API
    API -->|"authorize calls"| Auth
    API -->|"read and write records"| BackendDB
    Camera -->|"video frames"| Vision
    Vision -->|"face labels and scores"| Device
    Device -->|"cache templates and queued events"| DeviceDB
    Device -->|"K U N serial commands"| Arduino
    Device -->|"event and unknown photo"| API
    API -->|"send alert with JPEG"| Gmail
```

### Technology Stack Summary

| Layer | Technology | Version | Purpose |
|---|---|---|---|
| Dashboard | React | 18.3 | Admin UI for people, devices, enrollment, and events |
| Frontend build | Vite | 6.0 | Development server and production build |
| API | Python and FastAPI | Python 3.10+; FastAPI 0.115+ | Authenticated REST services and event handling |
| ORM and validation | SQLAlchemy and Pydantic | SQLAlchemy 2.0+; Pydantic 2.8+ | Database persistence and API schemas |
| Edge vision | OpenCV YuNet and SFace | SFace 2021dec | Detect faces and produce 128-value embeddings |
| Storage | SQLite | Local database files | Backend records and local device cache/queue |
| Hardware | Arduino UNO | Sketch uses 9600 baud | Drives buzzer according to serial commands |
| Email | Gmail SMTP | STARTTLS on port 587 | Delivers unknown-person photo alerts |

### Data Storage & External Services

The backend SQLite database stores administrators, registered people, devices, face templates, and recognition events. A separate device SQLite database caches synchronized templates and retains pending event uploads while offline. The backend communicates with Gmail SMTP to send unknown-episode alerts with the captured JPEG attachment.

### Key Architectural Decisions

- The device uses its own API key; administrator dashboard requests use JWT bearer tokens.
- Face matching runs on the PC using synchronized local templates, so camera frames are not continuously uploaded.
- Unknown event uploads are queued locally and can be retried after connectivity returns.

## Component Relationships

<!-- mermaid-checked: no \n, no em-dash/en-dash, no {} in labels, subgraphs are id["label"], arrows are -->|"label"|, all subgraphs closed by end, ids unique -->
```mermaid
flowchart LR
    subgraph cPresentation["Presentation and Device"]
        cDashboard["React dashboard"]
        cRuntime["Python device runtime"]
        cCamera["USB webcam"]
        cArduino["Arduino UNO buzzer"]
    end
    subgraph cBusiness["API and Recognition"]
        cAPI["FastAPI endpoints"]
        cAuth["Bearer authentication"]
        cVision["YuNet and SFace"]
        cEvent["Recognition event handling"]
        cEmail["Email outbox worker"]
    end
    subgraph cStorage["Persistence"]
        cBackendDB[("Backend SQLite")]
        cDeviceDB[("Device SQLite")]
    end
    cDashboard -->|"admin requests"| cAPI
    cRuntime -->|"device key requests"| cAPI
    cAPI -->|"checks identity"| cAuth
    cAPI -->|"stores people templates events"| cBackendDB
    cCamera -->|"frames"| cVision
    cVision -->|"per face results"| cRuntime
    cRuntime -->|"template cache and offline queue"| cDeviceDB
    cRuntime -->|"K U N commands"| cArduino
    cRuntime -->|"uploads event and JPEG"| cEvent
    cEvent -->|"durable pending alert"| cBackendDB
    cEmail -->|"reads pending alert"| cBackendDB
```

### Component Inventory

| Component | Layer | Type | Responsibility |
|---|---|---|---|
| React dashboard | Presentation | Web application | Admins manage people, devices, enrollment, and recognition history |
| Python device runtime | Device | Edge application | Synchronizes templates, recognizes faces, queues events, and drives serial output |
| YuNet and SFace | Recognition | OpenCV models | Detect faces and compare 128-dimensional embeddings |
| FastAPI endpoints | API | REST service | Handles authentication, enrollment, device sync, and event requests |
| Bearer authentication | Security | API dependency | Separates administrator JWT access from device API-key access |
| Recognition event handling | Backend | API component | Persists event information and accepted unknown-person photos |
| Email outbox worker | Backend | Background worker | Retries Gmail delivery and records delivery status |
| Backend SQLite | Data | Relational database | Stores registered identities, device data, templates, and events |
| Device SQLite | Device data | Local database | Stores synchronized templates and offline pending events |
| Arduino UNO and buzzer | Hardware | Serial-controlled output | Plays known and unknown alert patterns and stops on command |
