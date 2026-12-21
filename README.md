# Whisper Web UI

A full-stack speech-to-text web app that transcribes audio and video through an
**OpenAI-compatible Whisper API** (default: **Groq**). Bring your own API key,
upload a file or paste a YouTube / media URL, let FFmpeg preprocess the audio to
fit the provider's free-tier limits, and export the transcript as **plain text**
or **timestamp-corrected SRT**.

## Features

- **BYOK, encrypted**: the API key lives only in an encrypted `HttpOnly` cookie
  in your browser (Fernet, key derived from `APP_SECRET`). It is never written to
  disk, a database, or logs; the server decrypts it in memory only for the
  upstream request.
- **Models**: `whisper-large-v3` and `whisper-large-v3-turbo`, selectable per job.
- **Inputs**: local audio/video upload, YouTube/Vimeo/SoundCloud links via the
  bundled `yt-dlp` Python library, and direct media URLs fetched with SSRF protection.
- **Video download**: for platform URLs, choose a specific format from the
  available list and save the video file itself (video-only formats are merged
  with the best audio track using FFmpeg).
- **Preprocessing**: `ffprobe` inspection, video stripping, mono 16 kHz MP3 at an
  adaptive bitrate, optional FFmpeg `atempo` speed-up (with timestamp rescaling
  back to the original duration) and automatic splitting into multiple requests
  when a file still exceeds the upload limit.
- **Outputs**: `.txt` and `.srt` built from a single `verbose_json` request, with
  copy-to-clipboard (works on plain HTTP via an `execCommand` fallback) and
  downloads.
- **UI**: pre-flight summary (duration, size, plan, warnings), live plan preview
  for speed-up options, step-by-step progress, readable rate-limit/error messages.
- **Other providers**: an advanced Base URL setting accepts any
  OpenAI-compatible `http(s)` endpoint (including local servers).

## Requirements

- Python **3.11+**
- **ffmpeg** and **ffprobe** on `PATH` (e.g. `brew install ffmpeg`, `apt install ffmpeg`)
- **yt-dlp** — installed as `yt-dlp[default]` by `requirements.txt` and imported
  as a library, so the app always uses the bundled version (no system `yt-dlp`
  binary is looked up on `PATH`). The `[default]` extra bundles the EJS
  challenge-solver package (`yt-dlp-ejs`); a JavaScript runtime (`deno`, or
  `node`) is still needed for YouTube JS challenges. `YTDLP_REMOTE_COMPONENTS`
  (default `ejs:github`) remains available as a fallback.
- No Node.js needed for the frontend (the frontend is a single vanilla-JS page).

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt        # runtime deps
.venv/bin/pip install -r requirements-dev.txt    # pytest, for tests
cp .env.example .env                              # edit values as needed
```

Minimum `.env` for local use:

```dotenv
APP_ENV=development
APP_SECRET=<a long random string>
# api_token=<provider key, local testing only>
```

Generate an `APP_SECRET` with:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

## Run

```bash
.venv/bin/uvicorn app.main:create_app --factory --host 0.0.0.0 --port 8000
```

Then open `http://<server-ip>:8000` (or `http://localhost:8000`).

- Run **exactly one worker** (no `--workers N`): jobs and results live in memory.
- Do **not** use `--reload` in normal operation.
- `uvicorn --proxy-headers` plus `X-Forwarded-Proto: https` is respected if you
  later put a TLS reverse proxy in front.

Without `APP_ENV=development`, an unset `APP_SECRET` makes startup fail. In
development an ephemeral secret is generated with a warning — saved keys are
forgotten when the server restarts.

## Docker

A multi-architecture image (**linux/amd64** + **linux/arm64**) is built by
GitHub Actions (`.github/workflows/docker.yml`, using QEMU + Buildx) and
published to GitHub Container Registry when `main` is pushed or a `v*` tag is
pushed:

```
ghcr.io/ttforsd/whisper-webui:latest
```

The image bundles FFmpeg/ffprobe, Deno (yt-dlp's JS runtime) and `yt-dlp[default]`
(including the EJS challenge solver). No `.env` or API key is baked into it.

Build and run locally:

```bash
docker build -t whisper-webui .
docker run --rm -p 8000:8000 -e APP_SECRET="$(openssl rand -hex 32)" whisper-webui
```

Or use the example compose file (pulls the published image by default):

```bash
export APP_SECRET="$(openssl rand -hex 32)"   # or put it in a .env next to docker-compose.yml
docker compose up -d
```

Notes:
- `APP_SECRET` is required in production mode. For local trials set
  `APP_ENV=development` and `api_token=<key>` instead (server-side fallback).
- Temp files live under `/tmp/whisper-webui` inside the container; see the
  commented volume in `docker-compose.yml` to put them elsewhere.
- Run a single worker (the image's default command does); jobs are in memory.
- Published tags: `latest` and `main` (default branch push), the git tag plus
  semver forms for `v*` tags (e.g. `v1.2.3`, `1.2.3`, `1.2`), and `sha-<commit>`.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `APP_ENV` | `production` | `development` enables the server-side `api_token` fallback and an ephemeral `APP_SECRET`. |
| `APP_SECRET` | — | Secret used to derive the cookie encryption key. Required in production. |
| `COOKIE_SECURE` | `auto` | `auto` sets the cookie `Secure` flag only on HTTPS requests; `true`/`false` force it. |
| `api_token` | — | Local testing only: used server-side when no browser key is saved and `APP_ENV=development`. Never sent to the browser. |
| `GROQ_BASE_URL` | `https://api.groq.com/openai/v1` | Default OpenAI-compatible base URL. |
| `GROQ_MAX_UPLOAD_MB` | `25` | Provider upload limit (free tier). |
| `GROQ_RPM` / `GROQ_RPD` | `10` / `100` | Requests per minute/day limits used for pacing and warnings. |
| `GROQ_ASH_SECONDS` / `GROQ_ASD_SECONDS` | `1800` / `7200` | Audio-seconds per hour/day limits used for warnings and speed-up suggestions. |
| `GROQ_LADDER_KBPS` | `128,96,64,48,32,24,16` | MP3 bitrate ladder used to fit the upload limit. |
| `MAX_SPEEDUP` / `MAX_CHUNKS` | `4.0` / `24` | Limits for `atempo` speed-up and split parts. |
| `AUTO_RETRY_MAX_WAIT_S` | `20` | On HTTP 429, wait and retry when `retry-after` is at most this (up to 2 retries). |
| `MAX_UPLOAD_MB` / `MAX_DOWNLOAD_MB` | `2048` / `2048` | Incoming file/URL download caps (independent of the 25 MB provider cap). |
| `JOB_TTL_S` / `CONFIRM_TTL_S` | `3600` / `1800` | Janitor: idle time before terminal / unconfirmed jobs are removed. |
| `MAX_CONCURRENT_JOBS` / `MAX_JOBS` | `2` / `50` | Concurrency and store size limits. |
| `FFMPEG_BIN` / `FFPROBE_BIN` | `ffmpeg` / `ffprobe` | Tool names or paths. |
| `YTDLP_REMOTE_COMPONENTS` | `ejs:github` | Remote components the bundled yt-dlp may fetch for YouTube JS challenges (`none` disables). |
| `YTDLP_PLAYER_CLIENT` | — | Force the YouTube player client(s) for the first attempt (e.g. `web_safari,android_vr`). |
| `YTDLP_PLAYER_CLIENT_FALLBACKS` | `web_embedded,mweb,tv_simply` | Alternative player clients tried in order when a media download is rejected with HTTP 403 (`none` disables). |
| `YTDLP_COOKIES_FILE` | — | Path to a Netscape-format `cookies.txt` for videos that require sign-in / fail bot checks. |
| `YTDLP_COOKIES_FROM_BROWSER` | — | Read cookies from a local browser instead: `chrome`, `chromium`, `firefox`, `edge`, `safari`, `brave`, `opera`, `vivaldi`, `whale`. |
| `ALLOWED_PLATFORM_HOSTS` | `youtube.com,youtu.be,youtube-nocookie.com,vimeo.com,soundcloud.com` | Hosts routed to yt-dlp (suffix match). Everything else is SSRF-checked direct fetch. |
| `TMP_ROOT` | `<system temp>/whisper-webui` | Where per-job temp directories (`job-<id>`) are created. |

Provider limits default to the Groq free tier verified from Groq's docs:
25 MB max upload, `whisper-large-v3` / `whisper-large-v3-turbo`, 10 RPM,
100 RPD, 1800 audio-seconds/hour, 7200 audio-seconds/day. If Groq changes its
limits, update them here via the environment variables.

## HTTP-only home-server notes

The app works fully over plain HTTP (e.g. `http://192.168.1.20:8000`) with no
TLS setup — no Web Crypto and no `navigator.clipboard` are required:

- The `Secure` cookie attribute is applied only for HTTPS requests (`COOKIE_SECURE=auto`),
  because browsers drop `Secure` cookies on plain-HTTP non-localhost origins.
- Copy-to-clipboard falls back to `document.execCommand("copy")`.
- **Traffic is not encrypted.** Anyone on the same network can read the API key
  cookie/request body in transit. Host it on a trusted LAN only, or put a TLS
  reverse proxy in front. The cookie is encrypted at rest by the server secret.
- **The app has no login.** Anyone who can reach the port can submit jobs (and,
  in `APP_ENV=development` with `api_token` set, spend that key). Do not expose
  it to untrusted networks or the public internet without adding your own auth,
  and don't use `APP_ENV=development` on shared networks.
- API keys entered by a browser user are only ever stored in their own cookie.

## How transcription works

1. **Upload** — the file is streamed to a per-job temp directory (bounded by
   `MAX_UPLOAD_MB`) and inspected with `ffprobe` (duration, size, streams).
   **URL** — allowlisted platform hosts are downloaded with the bundled
   `yt_dlp` Python library (progress hooks report bytes; cancel/timeout aborts
   the download); any other URL is resolved,
   rejected unless every resolved IP is globally routable, pinned to the
   validated IP (defeating DNS rebinding), and fetched with timeouts, a size cap
   and re-validated redirects.
2. **Pre-flight plan** (pure logic in `app/plan.py`) — picks the highest MP3
   bitrate from the ladder that fits 97 % of the upload limit for the processed
   duration; if even the lowest bitrate cannot fit, the file is split into equal
   chunks (each a separate API request). Warnings flag duration/request limits
   and suggest speed-up factors.
3. **Preprocessing** — FFmpeg transcodes to mono 16 kHz MP3 (`libmp3lame`,
   strips video), applies `atempo` if speed-up is enabled, steps down a bitrate
   rung if the real output is over budget, and splits into chunks when needed.
   The processed duration is measured, not assumed.
4. **Transcription** — one `POST {base}/audio/transcriptions` per chunk with
   `response_format=verbose_json` and `timestamp_granularities[]=segment`.
   Chunks are paced to `GROQ_RPM`. `retry-after` and `x-ratelimit-*` headers are
   parsed; short 429 waits are retried automatically, longer ones produce a
   human-readable message with the reset time. Error text is sanitized so the
   API key cannot leak.
5. **Formatting** — plain text comes from chunk texts; SRT is built from merged
   segments with `original_ts = (chunk_offset + segment_ts) × speed_factor`, so
   timestamps always match the original media duration.
6. **Cleanup** — the job's temp directory is deleted as soon as transcription
   finishes, fails, or is cancelled; abandoned jobs are removed by a janitor.

## HTTP API (summary)

| Method & path | Purpose |
|---|---|
| `GET /` | The single-page UI. |
| `GET /api/settings`, `PUT /api/settings` | Key / base URL / model status and updates (`api_key`, `clear_key`, `base_url`, `model`). Never returns the key. |
| `GET /api/meta`, `POST /api/plan` | Bootstrap metadata and live preprocessing-plan preview. |
| `POST /api/formats` | List available download formats for a platform URL (`{"url"}`) — video/audio formats with sizes. |
| `POST /api/jobs` | Create a job: multipart `file` upload, JSON `{"url"}` for transcription, or JSON `{"url", "mode": "download", "format_id"?, "merge"?}` to save the video file (platform URLs only). |
| `GET /api/jobs/{id}` | Job snapshot: kind, state, progress, preflight, warnings, result, error. |
| `GET /api/jobs/{id}/file` | Download the saved video file of a finished download job (`Content-Disposition: attachment`). |
| `POST /api/jobs/{id}/transcribe` | Start transcription: `{"model", "language", "speedup": {"enabled", "factor"}}`. |
| `DELETE /api/jobs/{id}` | Cancel an active job, or remove a finished one. |
| `GET /healthz` | Tool availability check. |

Errors use the uniform shape `{"error": {"code", "message"}}`.

## Troubleshooting

- **YouTube fails with `HTTP Error 403: Forbidden` or "unable to download video data"**:
  metadata was extracted but the media request was rejected. Common causes:
  a player client that needs a PO token for the stream, a video that requires
  sign-in (age-restricted/members-only), or an outdated yt-dlp.
  - The app automatically retries such failures with alternative player
    clients (`YTDLP_PLAYER_CLIENT_FALLBACKS`, default `web_embedded,mweb,tv_simply`).
    You can force a client with `YTDLP_PLAYER_CLIENT` (e.g. `web_embedded`).
  - For sign-in-required videos, provide cookies: export a `cookies.txt`
    (Netscape format) and set `YTDLP_COOKIES_FILE=/path/to/cookies.txt`, or set
    `YTDLP_COOKIES_FROM_BROWSER=chrome` (or `firefox`, `edge`, `safari`, …) on a
    machine where that browser is logged in to YouTube.
  - Update the bundled yt-dlp: `.venv/bin/pip install -U "yt-dlp[default]"`
    (or try the nightly: `.venv/bin/pip install --pre -U "yt-dlp[default]"`).
    The app imports the pip-installed package, so a stale system `yt-dlp`
    binary is never used.
  - Stubborn videos can also use a PO-token provider plugin
    (`bgutil-ytdlp-pot-provider`) installed into the same venv; yt-dlp loads
    plugins automatically. See the yt-dlp PO Token Guide.
- **"Too large" / bitrate plan looks wrong**: provider limits are env-overridable;
  see the table above.

## Tests

```bash
.venv/bin/pytest -q
```

Coverage includes SRT/timestamp rescaling, the preprocessing plan, cookie
encryption/validation, SSRF IP ranges and pinned fetching, FFmpeg/ffprobe
integration (skipped if the tools are absent), yt-dlp library download
(mocked `yt_dlp` module), the transcription client (httpx `MockTransport`),
jobs/pipeline orchestration, and the HTTP routes. No test reads `.env` or
contacts the network.

## Project layout

```
app/
  main.py        app factory, lifespan, janitor, error handlers (loads .env)
  routes.py      HTTP endpoints
  config.py      environment settings (pure)
  security.py    Fernet cookie, validation, key resolution
  ssrf.py        SSRF-safe direct fetching
  media.py       ffprobe / ffmpeg wrappers, yt-dlp library download, URL classification
  plan.py        preprocessing plan (bitrate, chunking, speed-up)
  srt.py         SRT / text formatting, timestamp rescaling
  transcribe.py  OpenAI-compatible transcription client
  jobs.py        in-memory jobs, temp dirs, janitor
  pipeline.py    job orchestration
  languages.py   ISO-639-1 language list
  templates/index.html, static/app.js, static/style.css
tests/           pytest suite
```
