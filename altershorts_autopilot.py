#!/usr/bin/env python3
"""
Altershorts (@Altershorts-d9k) — Continuous Shorts Automation Worker

Designed to run continuously on a schedule (e.g., GitHub Actions cron or local loop).
On every run, it scans your "Altershorts Content Calendar & Script Pipeline" Google Sheet:

  1. IDEA -> SCRIPTING:
     Finds every row with Status == "Idea" that has a Working Title or Topic,
     generates Hook, YouTube Title, Description & Hashtags, Tags, a single
     copy-paste Master Video Prompt (col L), and 7 Storyboard scenes using Gemini
     (gemini-3.8-flash with fallback), writes them to the Sheet, and updates
     Status to "Scripting".

  2. READY TO UPLOAD -> PUBLISHED (optional, when videos/<ID>.mp4 + OAuth token exist):
     Finds rows with Status == "Scheduled" or "Ready to Upload" where videos/<ID>.mp4
     exists, uploads the Short to YouTube via OAuth 2.0, writes Published URL, and
     updates Status to "Published".

Required environment variables:
    GOOGLE_SERVICE_ACCOUNT_FILE   Path to service_account.json
    GEMINI_API_KEY                Google AI Studio API key

Optional (for Stage 2 auto-upload):
    YOUTUBE_TOKEN_JSON            Path to youtube_token.json (OAuth refresh token)
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

CALENDAR_SHEET_ID = os.environ.get(
    "CALENDAR_SHEET_ID", "1o3WGyNXw5Xn-A4BCsiTll3ejj6YN9payoAVB8O7o_5A"
)
CALENDAR_TAB = "Content Calendar"
STORYBOARD_TAB = "Storyboard & Prompts"
GEMINI_MODELS = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]

STORYBOARD_HEADERS = [
    "Short ID",
    "Working Title",
    "Scene #",
    "Timecode",
    "Visual Style / Aspect",
    "AI Image Prompt",
    "AI Video Motion Prompt",
    "Voiceover Line",
    "SFX / Music Cue",
]


def call_gemini_json(prompt: str, api_key: str) -> dict[str, Any]:
    """Call Gemini API with automatic retry and model fallback on 429/503."""
    last_err = ""
    for model in GEMINI_MODELS:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}"
            f":generateContent?key={urllib.parse.quote(api_key)}"
        )
        payload = json.dumps(
            {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseMimeType": "application/json"},
            }
        ).encode("utf-8")

        for _ in range(2):
            req = urllib.request.Request(
                url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
            )
            try:
                with urllib.request.urlopen(req, timeout=45) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                text = body["candidates"][0]["content"]["parts"][0]["text"]
                return json.loads(text)
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")
                last_err = f"{model} HTTP {exc.code}: {err_body}"
                if exc.code in (429, 503):
                    time.sleep(2)
                    continue
                raise RuntimeError(last_err) from exc
    raise RuntimeError(last_err)


def process_ideas(ss: Any, gemini_key: str) -> int:
    """Process all rows with Status == 'Idea' and generate metadata, master prompt, + storyboard."""
    cal_ws = ss.worksheet(CALENDAR_TAB)
    rows = cal_ws.get_all_values()
    if len(rows) < 2:
        return 0

    # Ensure column L header exists
    header = rows[0]
    if len(header) < 12 or not header[11].strip():
        cal_ws.update_cell(1, 12, "Master Video Prompt")

    try:
        sb_ws = ss.worksheet(STORYBOARD_TAB)
    except Exception:
        sb_ws = ss.add_worksheet(title=STORYBOARD_TAB, rows=200, cols=len(STORYBOARD_HEADERS))
        sb_ws.append_row(STORYBOARD_HEADERS)

    processed = 0
    for row_idx, row in enumerate(rows[1:], start=2):
        padded = row + [""] * max(0, 12 - len(row))
        short_id = padded[0].strip() or f"SHORT-{row_idx - 1:03d}"
        working_title = padded[1].strip()
        topic = padded[2].strip()
        status = padded[4].strip()
        yt_title = padded[7].strip()

        if status.lower() != "idea":
            continue
        if not working_title and not topic:
            continue
        if yt_title:
            cal_ws.update_cell(row_idx, 5, "Scripting")
            continue

        print(f"[Idea -> Scripting] Processing {short_id} (row {row_idx})...")
        prompt = (
            "You are a YouTube Shorts producer & storyboard director for @Altershorts-d9k (vertical 9:16).\n"
            f"Short ID: {short_id}\n"
            f"Working Title: {working_title}\n"
            f"Topic / Angle: {topic}\n"
            "Return ONLY valid JSON with these exact keys:\n"
            "{\n"
            '  "hook": "1 punchy 0-3 second spoken hook",\n'
            '  "youtube_title": "1 high-CTR Shorts title under 60 characters",\n'
            '  "description": "2-sentence Shorts description + 3 relevant #hashtags",\n'
            '  "tags": "comma-separated list of 6-8 YouTube tags",\n'
            '  "master_video_prompt": "One complete copy-paste prompt combining 9:16 vertical style, consistent character description, and all timecoded [0:00-0:04] visual, camera motion, Voiceover, and SFX cues for an AI video generator.",\n'
            '  "scenes": [\n'
            "    {\n"
            '      "scene_number": 1,\n'
            '      "timecode": "0:00-0:04",\n'
            '      "visual_style": "9:16 vertical, vibrant 3D animated style, soft studio lighting",\n'
            '      "image_prompt": "Detailed still-frame prompt (no text overlays)",\n'
            '      "video_motion_prompt": "Camera move + character motion",\n'
            '      "voiceover_line": "Spoken line for this scene",\n'
            '      "sfx_music_cue": "SFX and background music cue"\n'
            "    }\n"
            "  ]\n"
            "}\n"
            "Include 6 to 8 scenes totaling ~45 seconds with consistent character appearance."
        )

        data = call_gemini_json(prompt, gemini_key)
        cal_ws.update_cell(row_idx, 1, short_id)
        cal_ws.update_cell(row_idx, 4, data.get("hook", ""))
        cal_ws.update_cell(row_idx, 5, "Scripting")
        cal_ws.update_cell(row_idx, 8, data.get("youtube_title", ""))
        cal_ws.update_cell(row_idx, 9, data.get("description", ""))
        cal_ws.update_cell(row_idx, 10, data.get("tags", ""))
        cal_ws.update_cell(row_idx, 12, data.get("master_video_prompt", ""))

        scenes = data.get("scenes", [])
        if scenes:
            sb_rows = [
                [
                    short_id,
                    working_title or data.get("youtube_title", ""),
                    s.get("scene_number", i + 1),
                    s.get("timecode", ""),
                    s.get("visual_style", "9:16 vertical"),
                    s.get("image_prompt", ""),
                    s.get("video_motion_prompt", ""),
                    s.get("voiceover_line", ""),
                    s.get("sfx_music_cue", ""),
                ]
                for i, s in enumerate(scenes)
            ]
            sb_ws.append_rows(sb_rows, value_input_option="USER_ENTERED")

        processed += 1
        print(f"  -> Generated metadata, master prompt, + {len(scenes)} storyboard scenes for {short_id}.")

    return processed


def process_uploads(ss: Any, token_path: str) -> int:
    """Upload any 'Scheduled' or 'Ready to Upload' Short whose videos/<ID>.mp4 exists."""
    if not token_path or not os.path.exists(token_path):
        return 0

    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload

    cal_ws = ss.worksheet(CALENDAR_TAB)
    rows = cal_ws.get_all_values()
    if len(rows) < 2:
        return 0

    creds = Credentials.from_authorized_user_file(
        token_path, ["https://www.googleapis.com/auth/youtube.upload"]
    )
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
        with open(token_path, "w", encoding="utf-8") as f:
            f.write(creds.to_json())

    youtube = build("youtube", "v3", credentials=creds)
    uploaded = 0

    for row_idx, row in enumerate(rows[1:], start=2):
        padded = row + [""] * max(0, 11 - len(row))
        short_id = padded[0].strip()
        status = padded[4].strip().lower()
        published_url = padded[10].strip()

        if status not in ("scheduled", "ready to upload") or published_url or not short_id:
            continue

        video_path = os.path.join("videos", f"{short_id}.mp4")
        if not os.path.exists(video_path):
            continue

        title = (padded[7] or padded[1] or short_id).strip()[:100]
        description = padded[8].strip()
        tags = [t.strip() for t in padded[9].split(",") if t.strip()]

        print(f"[Upload -> Published] Uploading {video_path} as '{title}'...")
        media = MediaFileUpload(video_path, chunksize=-1, resumable=True)
        req = youtube.videos().insert(
            part="snippet,status",
            body={
                "snippet": {
                    "title": title,
                    "description": description,
                    "tags": tags,
                    "categoryId": "22",
                },
                "status": {"privacyStatus": "unlisted", "selfDeclaredMadeForKids": False},
            },
            media_body=media,
        )
        resp = None
        while resp is None:
            _, resp = req.next_chunk()

        url = f"https://www.youtube.com/shorts/{resp['id']}"
        cal_ws.update_cell(row_idx, 5, "Published")
        cal_ws.update_cell(row_idx, 11, url)
        uploaded += 1
        print(f"  -> Published {short_id}: {url}")

    return uploaded


def main() -> int:
    sa_file = os.environ.get("GOOGLE_SERVICE_ACCOUNT_FILE", "service_account.json")
    gemini_key = os.environ.get("GEMINI_API_KEY", "")
    token_file = os.environ.get("YOUTUBE_TOKEN_JSON", "youtube_token.json")

    if not os.path.exists(sa_file):
        print(f"Error: Service account file not found: {sa_file}", file=sys.stderr)
        return 1
    if not gemini_key:
        print("Error: GEMINI_API_KEY environment variable is required.", file=sys.stderr)
        return 1

    import gspread

    gc = gspread.service_account(filename=sa_file)
    ss = gc.open_by_key(CALENDAR_SHEET_ID)

    ideas_done = process_ideas(ss, gemini_key)
    uploads_done = process_uploads(ss, token_file)
    print(f"Autopilot cycle complete: {ideas_done} idea(s) scripted, {uploads_done} video(s) uploaded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
