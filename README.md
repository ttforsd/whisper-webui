# Whisper Web UI

Full-stack speech-to-text app: transcribe audio/video through an
**OpenAI-compatible Whisper API** (default **Groq**) with your own API key and
export **plain text** or **timestamp-corrected SRT**. Upload a file, paste a
YouTube/media URL, or download a video in a chosen format. FFmpeg preprocesses
audio so it fits free-tier limits.

## Features

- **BYOK, encrypted** — the key lives only in an encrypted `HttpOnly` cookie
  (`APP_SECRET`-derived Fernet); never written to disk, a database, or logs.
- **Models** — `whisper-large-v3` / `whisper-large-v3-turbo`; any
  OpenAI-compatible base URL via Settings → Advanced.
- **Inputs** — file upload; YouTube/Vimeo/SoundCloud via the bundled `yt-dlp`
  library; direct URLs via SSRF-protected fetch (public IPs only, pinned DNS,
  size cap, re-validated redirects).
- **Video download** — list a platform video's formats and save one to your
  device; video-only formats merge with the best audio (FFmpeg).
- **Preprocessing** — ffprobe inspection, video stripping, mono 16 kHz MP3 at an
  adaptive bitrate, optional `atempo` speed-up (timestamps rescaled), automatic
  splitting into multiple requests when needed.
- **Outputs** — `.txt` + `.srt` from one `verbose_json` call, with copy
  (works on plain HTTP) and download.
- **UI** — pre-flight summary, live plan preview, step progress, readable
  rate-limit and error messages.

## Requirements

- Python 3.11+ and `ffmpeg`/`ffprobe` on `PATH`
- `deno` (or `node` 22+) for YouTube JS challenges — optional for other sources

`requirements.txt` installs `yt-dlp[default]` (imported as a library, includes
the EJS challenge solver) — no system `yt-dlp` binary is used.

## Setup and run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env
python -c "import secrets; print(secrets.token_urlsafe(48))"   # put into APP_SECRET in .env
.venv/bin/uvicorn app.main:create_app --factory --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` (or `http://<server-ip>:8000`).

Minimal `.env`: `APP_ENV=development`, `APP_SECRET=<random>`, optional
`api_token=<key>` for local trials (server-side fallback, never sent to the
browser).

- Run **one worker** (no `--workers`); jobs live in memory.
- Production requires `APP_SECRET`; in development an ephemeral secret is
  generated (saved browser keys are lost on restart).
- Behind a TLS proxy, `uvicorn --proxy-headers` honors `X-Forwarded-Proto`.

## Docker

A multi-arch image (**linux/amd64** + **linux/arm64**) is published to GHCR by
GitHub Actions on every `main` push or `v*` tag (markdown-only pushes are skipped):

```
ghcr.io/ttforsd/whisper-webui:latest
```

The image bundles FFmpeg, Deno and `yt-dlp[default]`; no secrets are baked in.

```bash
# build and run locally
docker build -t whisper-webui .
docker run --rm -p 8000:8000 -e APP_SECRET="$(openssl rand -hex 32)" whisper-webui

# or run the published image via the example compose file
export APP_SECRET="$(openssl rand -hex 32)"
docker compose up -d
```

- Temp files live in `/tmp/whisper-webui` inside the container (see the
  commented volume in `docker-compose.yml`).
- Local trials: pass `APP_ENV=development` + `api_token=<key>` instead of `APP_SECRET`.
- Tags: `latest`/`main`; on `v1.2.3` also `v1.2.3`, `1.2.3`, `1.2`; plus `sha-<commit>`.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `APP_ENV` | `production` | `development` enables the `api_token` fallback and an ephemeral `APP_SECRET`. |
| `APP_SECRET` | — | Derives the cookie encryption key. Required in production. |
| `COOKIE_SECURE` | `auto` | `auto` = `Secure` cookie only on HTTPS; `true`/`false` force it. |
| `api_token` | — | Local testing only: server-side key when no browser key is saved and `APP_ENV=development`. |
| `GROQ_BASE_URL` | `https://api.groq.com/openai/v1` | Default OpenAI-compatible base URL. |
| `GROQ_MAX_UPLOAD_MB` | `25` | Provider upload limit (free tier). |
| `GROQ_RPM` / `GROQ_RPD` | `10` / `100` | Requests per minute/day: pacing and warnings. |
| `GROQ_ASH_SECONDS` / `GROQ_ASD_SECONDS` | `1800` / `7200` | Audio-seconds per hour/day: warnings and speed-up suggestions. |
| `GROQ_LADDER_KBPS` | `128,96,64,48,32,24,16` | MP3 bitrate ladder for fitting the upload limit. |
| `MAX_SPEEDUP` / `MAX_CHUNKS` | `4.0` / `24` | Limits for `atempo` speed-up and split parts. |
| `AUTO_RETRY_MAX_WAIT_S` | `20` | Auto-wait and retry HTTP 429 when `retry-after` ≤ this (max 2 retries). |
| `MAX_UPLOAD_MB` / `MAX_DOWNLOAD_MB` | `2048` / `2048` | Incoming file / URL download caps. |
| `JOB_TTL_S` / `CONFIRM_TTL_S` | `3600` / `1800` | Janitor idle time before terminal / unconfirmed jobs are removed. |
| `MAX_CONCURRENT_JOBS` / `MAX_JOBS` | `2` / `50` | Concurrency and store size limits. |
| `FFMPEG_BIN` / `FFPROBE_BIN` | `ffmpeg` / `ffprobe` | Tool names or paths. |
| `YTDLP_REMOTE_COMPONENTS` | `ejs:github` | Remote components yt-dlp may fetch for YouTube JS challenges (`none` disables). |
| `YTDLP_PLAYER_CLIENT` | — | Force YouTube player client(s) for the first attempt. |
| `YTDLP_PLAYER_CLIENT_FALLBACKS` | `web_embedded,mweb,tv_simply` | Clients tried on HTTP 403 (`none` disables). |
| `YTDLP_COOKIES_FILE` | — | Netscape `cookies.txt` for sign-in-required videos. |
| `YTDLP_COOKIES_FROM_BROWSER` | — | Read cookies from a local browser: `chrome`, `firefox`, `edge`, `safari`, … |
| `ALLOWED_PLATFORM_HOSTS` | `youtube.com,youtu.be,youtube-nocookie.com,vimeo.com,soundcloud.com` | Hosts routed to yt-dlp (suffix match); others are SSRF-checked direct fetch. |
| `TMP_ROOT` | `<system temp>/whisper-webui` | Where per-job temp directories (`job-<id>`) are created. |

Provider limits default to Groq's free tier (verified Dec 2026): 25 MB upload,
10 RPM, 100 RPD, 1800 audio-seconds/hour, 7200 audio-seconds/day. Override via
the variables above if they change.

## Plain-HTTP / LAN notes

The app works fully over plain HTTP (e.g. `http://192.168.1.20:8000`):

- `COOKIE_SECURE=auto` sets the cookie `Secure` flag only on HTTPS (browsers
  drop `Secure` cookies on plain-HTTP non-localhost origins); copy falls back to
  `document.execCommand`.
- **Traffic is unencrypted** — anyone on the LAN can read the key cookie and
  request bodies; use a trusted network or a TLS proxy.
- **No login** — anyone who can reach the port can submit jobs, and in
  `APP_ENV=development` with `api_token` set can spend that key. Don't expose it
  publicly.

## How it works

1. **Acquire** — uploads stream to a per-job temp dir; platform URLs download
   via the bundled `yt-dlp` (automatic 403 client fallbacks); other URLs are
   SSRF-validated, pinned to the resolved IP, and fetched with size/timeout caps.
2. **Plan** — highest MP3 bitrate from the ladder that fits the upload limit;
   if even the lowest doesn't fit, split into equal chunks (one API request
   each). Warnings suggest speed-up factors when duration/request limits are
   exceeded.
3. **Preprocess** — FFmpeg normalizes to mono 16 kHz MP3 (video stripped),
   applies `atempo` if enabled, steps down a bitrate rung if needed, splits
   chunks; the processed duration is measured.
4. **Transcribe** — one `POST {base}/audio/transcriptions` per chunk
   (`verbose_json`, segment timestamps), paced to `GROQ_RPM`; `retry-after` and
   `x-ratelimit-*` are parsed (short 429 waits retried); errors are sanitized so
   the key can't leak.
5. **Format** — text from chunk texts; SRT timestamps rescaled to the original
   duration.
6. **Cleanup** — temp files are deleted when a transcription ends/fails/is
   cancelled; downloaded videos stay until the job is removed or expires.

## HTTP API

| Method & path | Purpose |
|---|---|
| `GET /` | The single-page UI. |
| `GET /api/settings`, `PUT /api/settings` | Key / base URL / model status and updates (`api_key`, `clear_key`, `base_url`, `model`). Never returns the key. |
| `GET /api/meta`, `POST /api/plan` | Bootstrap metadata and live preprocessing-plan preview. |
| `POST /api/formats` | List download formats for a platform URL (`{"url"}`). |
| `POST /api/jobs` | Create a job: multipart `file`, JSON `{"url"}` to transcribe, or JSON `{"url", "mode": "download", "format_id"?, "merge"?, "ext"?}` to save a video (platform URLs only). |
| `GET /api/jobs/{id}` | Job snapshot: kind, state, progress, preflight, warnings, result, error. |
| `GET /api/jobs/{id}/file` | Download the saved video file of a finished download job. |
| `POST /api/jobs/{id}/transcribe` | Start transcription: `{"model", "language", "speedup": {"enabled", "factor"}}`. |
| `DELETE /api/jobs/{id}` | Cancel an active job, or remove a finished one. |
| `GET /healthz` | Tool availability check. |

Errors use the uniform shape `{"error": {"code", "message"}}`.

## Troubleshooting

- **YouTube 403 / "unable to download video data"** — metadata extracted but
  the media request was rejected (PO-token-restricted client, sign-in video, or
  old yt-dlp):
  - automatic fallback clients: `YTDLP_PLAYER_CLIENT_FALLBACKS` (default
    `web_embedded,mweb,tv_simply`); force one with `YTDLP_PLAYER_CLIENT`.
  - sign-in/age-restricted videos: `YTDLP_COOKIES_FILE=/path/to/cookies.txt`
    or `YTDLP_COOKIES_FROM_BROWSER=chrome|firefox|edge|safari|…`.
  - update: `.venv/bin/pip install -U "yt-dlp[default]"` (nightly: add `--pre`).
  - stubborn cases: install a PO-token provider plugin such as
    `bgutil-ytdlp-pot-provider` in the venv; yt-dlp loads plugins automatically.
- **Plan looks wrong** — provider limits are env-overridable (see table).

## Tests

```bash
.venv/bin/pytest -q
```

Covers plan/SRT math, cookie security, SSRF, FFmpeg integration, mocked yt-dlp
and transcription clients, jobs/pipeline and HTTP routes. No test reads `.env`
or touches the network.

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
