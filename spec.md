# Speech-to-Text Web App Specification (`spec.md`)

## 1. Overview
Build a full-stack web application that transcribes audio and video using an **OpenAI-compatible Whisper API**, defaulting to **Groq**. Users provide their own API key (never stored permanently on the server), upload a local file or paste a media/YouTube URL, preprocess audio to fit free-tier limits, and export transcriptions as **plain text** or **timestamp-corrected SRT**.

> **Agent Instruction:** Before implementing API calls, limits, or preprocessing thresholds, check the latest official **Groq documentation** for Speech-to-Text (Whisper) — including exact model IDs, OpenAI-compatible endpoint URLs, free-tier rate limits, max file size limits, supported formats, and response/rate-limit headers. Do not rely on hardcoded assumptions.

---

## 2. Core Requirements

### API Key & Security (BYOK)
- **User-provided key only:** In normal/production use, do not require or store a server-side API key.
- **Secure client-side storage:** Store the user's key in the browser using an encrypted cookie (`HttpOnly`, `Secure`, `SameSite=Strict` if read by the backend, encrypted via an env secret) or client-side Web Crypto encryption, with a clear option to remove/reset the key.
- **No persistence or logging:** Never write the API key to disk, a database, or server logs. Pass it strictly in memory to the upstream request.
- **OpenAI-compatible pattern:** Default to Groq's Whisper API base URL, with an optional advanced setting allowing users to override the base URL for other OpenAI-compatible providers.

### Local Trial & Testing (`.env`)
- For local trial/testing only, a `.env` file is present in the project root containing `api_token=...`.
- **Strict secret-handling rule for the agent:**
  - **Do NOT** read, `cat`, inspect, display, print, echo, log, or include the contents of `.env` or the value of `api_token` in terminal output, code, comments, or responses.
  - Only reference `api_token` indirectly through standard environment variable loading in code or test commands (e.g., `process.env.api_token` / `os.getenv("api_token")`), and ensure `.env` is listed in `.gitignore`.
  - Keep this fallback strictly scoped to local development/testing—do not commit it or expose it to the frontend.

### Models
- Support both Groq Whisper models: **`whisper-large-v3`** and **`whisper-large-v3-turbo`**.
- Verify the exact current model identifiers and differences from Groq's documentation, and let the user choose between them in the UI.

### Input Sources
- **File Upload:** Support common audio and video file formats.
- **URL Input:**
  - **YouTube / video platform links:** Extract audio using `yt-dlp` (or an equivalent reliable tool).
  - **Direct media URLs:** Safely fetch the media stream with proper timeouts and SSRF protection (block private/local IP ranges).

### Preprocessing (`ffmpeg`)
- Inspect the input media first (duration, size, channels, bitrate) using `ffprobe` (or equivalent).
- **Size optimization:** Automatically reduce file size to fit Groq's documented free-tier upload limit by stripping video, converting to **mono**, lowering the sample rate (e.g., 16 kHz), and reducing the audio bitrate adaptively as needed.
- **Rate-limit / duration handling:** Account for Groq's current free-tier hourly/daily audio duration and request limits (verify exact values in Groq docs).
  - Display clear warnings in the UI when a file exceeds the limit.
  - Provide an option to **speed up the audio** (e.g., via FFmpeg `atempo`) so longer recordings fit within the limit, while warning users about accuracy trade-offs.
  - Handle chunking/splitting if a file still exceeds the max upload size after compression.
- **Cleanup:** Store uploaded/downloaded/processed files only in a temporary directory and delete them immediately after transcription completes or fails.

### Transcription & Output Formats
- **Language selection:** Allow the user to pick a specific language or leave it on **Auto-detect** (default).
- **Output formats:** Support both **Plain Text (`.txt`)** and **SRT Subtitles (`.srt`)** (with copy-to-clipboard and download buttons).
  - Request the API format that lets you produce both from a single call to save quota.
  - **Timestamp adjustment:** If the audio was sped up during preprocessing, scale all SRT timestamps back to match the **original** unsped audio/video duration.

---

## 3. UI/UX & Error Handling
- **Settings:** Masked API key input (save/clear), optional custom Base URL, and model selector.
- **Pre-flight summary:** After selecting a file or URL, show its duration, original size, and whether preprocessing or speedup is recommended/required to meet Groq's limits.
- **Progress states:** Show clear progress through downloading, inspecting, preprocessing, transcribing, and formatting.
- **Rate-limit feedback:** Parse any rate-limit headers or `429` responses returned by Groq and display clear, human-readable status/retry messages.
- **Docs:** Include a `README.md` covering required system dependencies (`ffmpeg`, `yt-dlp`), environment variables, and setup/run instructions.
