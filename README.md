---
title: VisionLens V1 API
emoji: 👁️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# VisionLens V1 Backend API

FastAPI backend for **VisionLens V1** (*"See the World. Understand Everything."*), powered by ephemeral RAM computer vision (`OpenCV CLAHE`, `yolov8n.onnx`, `RapidOCR`, `lingua-py`), multi-tier cloud failover (`OCR.space`, `MyMemory`, `Lara Translate`, `Groq`, `Google Gemini`), **Supabase PostgreSQL (`port 5432`) + `pgvector`**, and **Upstash Redis**.

## Endpoints

- **Health Check:** `GET /health`
- **Swagger UI:** `GET /docs`
- **Auth (`/api/v1/auth`):** Registration, 40s Email-OTP login/resend, 5-day revocable JWT
- **User (`/api/v1/user`):** Settings, Lite ↔ Plus passkey, saved history, account deletion
- **Vision (`/api/v1/vision`):** RAM-only OCR/translation/pagination, Tap-to-Identify, text actions, `edge-tts`
- **Lensy AI (`/api/v1/lensy` — Plus Only):** Multimodal chat, More-Info handoff, private PDF/DOCX/Image RAG + global `rules.md` Row #1

## Required Hugging Face Space Secrets & Variables

Configure these under **Space Settings → Variables and secrets**:
- **Secrets:** `DATABASE_URL`, `REDIS_URL`, `JWT_SECRET_KEY`, `PLUS_SECRET_CODE`, `GROQ_API_KEY`, `GEMINI_API_KEY`, `BREVO_API_KEY`, `SENDER_EMAIL`, `OCR_SPACE_API_KEY`, `LARA_ACCESS_KEY_ID`, `LARA_ACCESS_KEY_SECRET`, `MYMEMORY_EMAIL` *(optional: `HF_TOKEN`, `GMAIL_APP_PASSWORD`)*
- **Variables:** `APP_ENV=production`, `DEV_OTP_BYPASS=false`, `CORS_ORIGINS=https://your-vercel-app.vercel.app`
