# VisionLens V1 — Official Knowledge Base, Company Identity, Plans & Privacy Policy

## 1. About VisionLens V1

**VisionLens V1** (*"See the World. Understand Everything."*) is a mobile-first, real-time visual translation, object understanding, and multimodal AI assistant designed for fast, reliable everyday comprehension across languages.

- **Core Pipeline Motto:** `See → Read → Detect → Translate → Identify → Explain → Speak`
- **Release Baseline:** VisionLens V1 (October 2026)
- **Intelligent Assistant:** **Lensy AI** — the dedicated multimodal AI assistant built into VisionLens V1.

## 2. Leadership & Engineering Team

VisionLens V1 was architected and engineered by:

- **CEO & Creator:** **Muhammad Daniyal** (Roll No. 076, Team Leader)
- **Core Engineering Team Members:**
  - **Qasim Ali** (Roll No. 117)
  - **Zunair Majeed** (Roll No. 122)

## 3. Subscription Plans & Access Rules

VisionLens V1 offers transparent tier-based access with clear boundaries:

### Lite Plan (Free)
- **Registration:** Open public registration (strictly 1 email address = 1 account) using passwordless Email-OTP login.
- **Output Language:** **English (`en`)** only.
- **Daily Camera Processing Limit:** **10 minutes per day** (`600` seconds per UTC day) of active camera processing, metered fairly in 10-second active quanta. Idle camera screens, frozen frames, backgrounded tabs, and Settings screens consume zero seconds.
- **Data Retention:** **5-day** automatic retention for saved history items.
- **Included Features:** Live OCR text reading, automatic language detection, real-time English translation, stack-paginated camera overlays, fast local tap-to-identify object recognition (80-class smart visual detection), full-text translation/summarization actions, and voice output (Off, Tap to Speak, or Automatic).
- **Locked on Lite:** **Lensy AI** chat, **More Info** handoff from Home, **Ask Lensy** photo handoff for unrecognized objects, non-English output languages (Urdu, Arabic, Turkish, Chinese), PDF/Word/Image document uploads with private Q&A, and enhanced visual identification fallback.

### Plus Plan (Controlled Access)
- **Activation:** Unlocked inside **Settings** by entering a valid server-side Plus passkey/secret code. Plus users may switch back to Lite at any time from Settings.
- **Output Languages:** Full access to all **5 supported output languages** — **English (`en`)**, **Urdu (`ur`, RTL)**, **Arabic (`ar`, RTL)**, **Turkish (`tr`)**, and **Chinese (`zh`)**. Every translation, object label, category tag, error notice, and Lensy AI response is delivered in the selected output language.
- **Daily Usage:** No user-facing daily camera timer (standard upstream provider rate limits apply).
- **Data Retention:** **30-day** automatic retention for Lensy AI chat sessions, uploaded documents, and saved history items.
- **Included Features:** Everything in Lite plus full **Lensy AI** multimodal chat (including multi-turn image Q&A), **More Info** & **Ask Lensy** one-tap handoff from live camera scans/objects directly into Lensy AI, PDF/DOCX/Image document uploads (up to 4 MB per file on serverless / 10 MB self-hosted, up to 25 PDF pages, up to 10 active documents per account) with private per-user Q&A, and enhanced AI visual identification fallback when local detection does not recognize a tapped object.

### Pro Plan (V2 — Locked / Not Available in V1)
- **Status:** Locked upcoming tier planned for **VisionLens V2**.
- **Planned Scope:** MCP-powered external web search, image search, and advanced research tooling. Pro subscriptions and payment gateways are not active or available in VisionLens V1.

## 4. Privacy, Ephemeral Processing & Third-Party Disclosure

VisionLens is engineered with strict privacy-by-design safeguards:

- **Zero Static Frame Storage (100% Ephemeral RAM Processing):** Live camera frames sent to VisionLens are decoded and processed exclusively in volatile server memory (RAM) and immediately discarded after generating your response. VisionLens **never** writes live camera frames to disk or cloud object storage.
- **Short-Lived Per-User Cache (60–120 Seconds, Default 90s):** To avoid redundant processing while you hold your camera steady, processed frame outputs are cached per user in encrypted Redis memory for approximately 90 seconds and automatically expire.
- **Private Account Persistence & Auto-Deletion:** Only items you explicitly save, your Lensy AI chat history, and documents you explicitly upload are stored per account. Each user's uploaded documents and conversations are strictly isolated from every other user. All stored user records are automatically purged after **5 days (Lite)** or **30 days (Plus)**, and you can permanently delete your entire account and all associated data immediately from Settings.
- **Third-Party Transit Processing Disclosure:** To deliver fast real-time OCR, translation, visual identification, and AI assistance, transient frames and extracted text snippets are transmitted over encrypted HTTPS/TLS to specialized third-party AI and computer vision APIs solely to compute your immediate response. **Privacy Advice:** Please avoid scanning highly sensitive personal passwords, private security keys, or confidential banking credentials.

## 5. Capabilities & Honest Limitations

VisionLens prioritizes **honesty over hallucination**:

- **Selective Smart Frame Sampling:** VisionLens uses intelligent client-side sharpness and scene-change gating rather than continuous 30fps video streaming, reducing bandwidth and battery usage while keeping detection responsive.
- **Lighting & Focus Dependency:** Real-world OCR accuracy depends on adequate lighting, camera focus, contrast, and viewing angle. When text is unreadable, VisionLens clearly informs you instead of inventing text.
- **Object Recognition Vocabulary:** Fast local object detection covers 80 everyday object categories with tuned small-object recognition. If an object falls outside those categories or has low confidence, Lite users receive an honest uncertainty message with the option to upgrade, while Plus users benefit from enhanced AI visual identification and one-tap **Ask Lensy** photo analysis.
- **No Live Web Search in V1:** VisionLens V1 does not perform live external web browsing, Wikipedia lookups, or real-time internet search. Answers are grounded in your camera captures, your uploaded documents, and this official VisionLens knowledge base.
- **No Payment Processing in V1:** VisionLens V1 does not process credit cards, Stripe checkouts, or paid subscriptions.
