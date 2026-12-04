#!/usr/bin/env python3
"""
Altershorts (@Altershorts-d9k) — End-to-End Continuous YouTube Shorts Pipeline

Runs all stages automatically on a schedule (e.g., GitHub Actions):
  1. SCRIPTING  (Idea -> Scripting):
     Uses viral Shorts / social media retention frameworks to generate a ~50-58s
     script (130-150 words across 8-10 scenes), Hook, high-CTR YouTube Title,
     SEO Description & Hashtags, Tags, Master Video Prompt, and Storyboard.
  2. GENERATING & EDITING  (Scripting -> Scheduled):
     Generates 9:16 AI scene images (Gemini Image API -> optional HuggingFace Flux ->
     free Pollinations.ai -> bold Pillow card fallback), overlays Shorts captions,
     generates natural-paced voiceover (edge-tts), and edits them into a 50-58s
     1080x1920 MP4 with alternating Ken Burns zoom/pan motion via ffmpeg.
  3. PUBLISHING  (Scheduled -> Published):
     If YOUTUBE_TOKEN_JSON is provided, uploads the MP4 to YouTube Studio with full
     metadata, saves Published URL to column K, and sets Status to Published.

Environment variables:
    GOOGLE_SERVICE_ACCOUNT_FILE   Path to service_account.json (required)
    GEMINI_API_KEY                Google AI Studio API key (required)
    HF_TOKEN                      Optional free Hugging Face token for Flux images
    YOUTUBE_TOKEN_JSON            Path to youtube_token.json (optional, for auto-publish)
    YOUTUBE_PRIVACY               "private", "unlisted", or "public" (default: "unlisted")
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
import sys
import tempfile
import textwrap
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
GEMINI_TEXT_MODELS = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
GEMINI_IMAGE_MODELS = [
    "gemini-nano-banana-2.1",
    "gemini-3.1-flash-image",
    "gemini-2.5-flash-image",
]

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
    """Call Gemini text API with retry and model fallback on 429/503."""
    last_err = ""
    for model in GEMINI_TEXT_MODELS:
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


def overlay_shorts_caption(img_path: str, caption: str) -> None:
    """Burn clean, centered Shorts subtitles onto the lower third of a 1080x1920 image."""
    if not caption.strip():
        return
    from PIL import Image, ImageDraw, ImageFont

    img = Image.open(img_path).convert("RGB").resize((1080, 1920))
    draw = ImageDraw.Draw(img)
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    font = ImageFont.truetype(font_path, 52) if os.path.exists(font_path) else ImageFont.load_default()

    lines = textwrap.wrap(caption.strip(), width=26)[:5]
    line_h = 70
    start_y = 1400 - (len(lines) * line_h) // 2

    for i, line in enumerate(lines):
        bbox = draw.textbbox((0, 0), line, font=font)
        text_w = bbox[2] - bbox[0]
        x = (1080 - text_w) // 2
        y = start_y + i * line_h
        for dx, dy in [(-3, -3), (3, -3), (-3, 3), (3, 3), (0, 4)]:
            draw.text((x + dx, y + dy), line, fill=(0, 0, 0), font=font)
        draw.text((x, y), line, fill=(255, 255, 255), font=font)

    img.save(img_path, "PNG")


def generate_scene_image(
    prompt: str, caption: str, scene_num: int, out_path: str, api_key: str
) -> None:
    """Generate a 9:16 scene image (Gemini -> HuggingFace -> Pollinations) + caption."""
    # 1. Try Gemini Image API
    payload = json.dumps(
        {
            "contents": [
                {"parts": [{"text": f"Vertical 9:16 frame, no text overlays. {prompt}"}]}
            ],
            "generationConfig": {
                "responseModalities": ["IMAGE"],
                "imageConfig": {"aspectRatio": "9:16"},
            },
        }
    ).encode("utf-8")

    for model in GEMINI_IMAGE_MODELS:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}"
            f":generateContent?key={urllib.parse.quote(api_key)}"
        )
        try:
            req = urllib.request.Request(
                url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            for part in body.get("candidates", [{}])[0].get("content", {}).get("parts", []):
                inline = part.get("inlineData") or part.get("inline_data")
                if inline and inline.get("data"):
                    with open(out_path, "wb") as f:
                        f.write(base64.b64decode(inline["data"]))
                    overlay_shorts_caption(out_path, caption)
                    return
        except Exception as exc:
            print(f"  [Image {model} skipped] {exc}")

    # 2. Try optional free Hugging Face Inference API (FLUX.1-schnell)
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if hf_token:
        try:
            hf_url = "https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell"
            hf_req = urllib.request.Request(
                hf_url,
                data=json.dumps({"inputs": f"9:16 vertical, no text, {prompt}"}).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {hf_token}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(hf_req, timeout=60) as resp:
                img_bytes = resp.read()
            if len(img_bytes) > 10000:
                with open(out_path, "wb") as f:
                    f.write(img_bytes)
                overlay_shorts_caption(out_path, caption)
                print(f"  [HuggingFace Flux] Generated AI image for Scene {scene_num}")
                return
        except Exception as exc:
            print(f"  [HuggingFace skipped] {exc}")

    # 3. Try free Pollinations AI image generator (no API key required)
    try:
        clean_prompt = urllib.parse.quote(f"{prompt}, vertical 9:16, no text")
        pol_url = (
            f"https://image.pollinations.ai/prompt/{clean_prompt}"
            f"?width=1080&height=1920&nologo=true&model=flux&seed={scene_num * 101}"
        )
        req = urllib.request.Request(pol_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            img_bytes = resp.read()
        if len(img_bytes) > 10000:
            with open(out_path, "wb") as f:
                f.write(img_bytes)
            overlay_shorts_caption(out_path, caption)
            print(f"  [Pollinations] Generated AI image for Scene {scene_num}")
            return
    except Exception as exc:
        print(f"  [Pollinations skipped] {exc}")

    raise RuntimeError(
        f"No image provider generated artwork for scene {scene_num}; "
        "refusing to build a video with a text-only fallback frame."
    )


async def _synthesize_tts(text: str, out_mp3: str) -> None:
    import edge_tts

    # Natural pace (+0%) keeps 130-150 words right around 50-58 seconds
    communicate = edge_tts.Communicate(text, voice="en-US-GuyNeural", rate="+0%")
    await communicate.save(out_mp3)


def generate_voiceover(text: str, out_mp3: str) -> float:
    """Generate voiceover MP3 via edge-tts and return duration in seconds."""
    asyncio.run(_synthesize_tts(text, out_mp3))
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            out_mp3,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(probe.stdout.strip() or "50.0")


def assemble_short_video(
    image_paths: list[str], audio_path: str, audio_duration: float, out_mp4: str
) -> float:
    """Edit 9:16 scene images + voiceover into a ~50-58s 1080x1920 MP4 with Ken Burns motion."""
    os.makedirs(os.path.dirname(out_mp4) or ".", exist_ok=True)
    # Ensure at least 48s (and max 58s for YouTube Shorts)
    target_duration = min(58.0, max(48.0, audio_duration + 1.5))
    per_scene = max(3.5, target_duration / max(1, len(image_paths)))

    with tempfile.TemporaryDirectory() as tmp:
        clip_paths = []
        for idx, img_path in enumerate(image_paths):
            clip = os.path.join(tmp, f"scene_{idx}.mp4")
            frames = int(per_scene * 30)
            # Alternate zoom-in and slow zoom-out for dynamic pacing
            if idx % 2 == 0:
                zp = f"zoompan=z='min(zoom+0.0010,1.14)':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1080x1920:fps=30"
            else:
                zp = f"zoompan=z='if(lte(zoom,1.0),1.14,max(1.001,zoom-0.0010))':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1080x1920:fps=30"

            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loop",
                    "1",
                    "-i",
                    img_path,
                    "-vf",
                    f"scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,{zp}",
                    "-t",
                    f"{per_scene:.2f}",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    clip,
                ],
                check=True,
                capture_output=True,
            )
            clip_paths.append(clip)

        concat_file = os.path.join(tmp, "concat.txt")
        with open(concat_file, "w", encoding="utf-8") as f:
            for c in clip_paths:
                f.write(f"file '{c}'\n")

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                concat_file,
                "-i",
                audio_path,
                "-af",
                "apad",
                "-t",
                f"{target_duration:.2f}",
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                out_mp4,
            ],
            check=True,
            capture_output=True,
        )
    return target_duration


def stage_script_ideas(ss: Any, gemini_key: str) -> int:
    """Stage 1: Turn 'Idea' rows into a ~55s viral Shorts script, metadata, Master Prompt, and Storyboard."""
    cal_ws = ss.worksheet(CALENDAR_TAB)
    rows = cal_ws.get_all_values()
    if len(rows) < 2:
        return 0

    header = rows[0]
    if len(header) < 12 or not header[11].strip():
        cal_ws.update_cell(1, 12, "Master Video Prompt")

    try:
        sb_ws = ss.worksheet(STORYBOARD_TAB)
    except Exception:
        sb_ws = ss.add_worksheet(title=STORYBOARD_TAB, rows=200, cols=len(STORYBOARD_HEADERS))
        sb_ws.append_row(STORYBOARD_HEADERS)

    count = 0
    for row_idx, row in enumerate(rows[1:], start=2):
        padded = row + [""] * max(0, 12 - len(row))
        short_id = padded[0].strip() or f"SHORT-{row_idx - 1:03d}"
        working_title = padded[1].strip()
        topic = padded[2].strip()
        status = padded[4].strip().lower()
        yt_title = padded[7].strip()

        if status != "idea" or (not working_title and not topic):
            continue
        if yt_title:
            cal_ws.update_cell(row_idx, 5, "Scripting")
            continue

        print(f"[Stage 1: Scripting] {short_id}...")
        prompt = (
            "You are an expert YouTube Shorts, TikTok, and Instagram Reels strategist for @Altershorts-d9k (vertical 9:16).\n"
            f"Short ID: {short_id}\nWorking Title: {working_title}\nTopic / Angle: {topic}\n"
            "Apply social media retention best practices:\n"
            "- 0-3s pattern-interrupt hook (bold curiosity gap or contrarian statement).\n"
            "- Open loops every 8-10 seconds so viewers watch to the end.\n"
            "- Write a FULL 50 to 58 second script (130 to 155 total spoken words across 8 to 10 scenes, ~15-20 words per scene).\n"
            "- Loopable ending that connects back to the hook + strong save/comment CTA.\n"
            "Return ONLY valid JSON with these exact keys:\n"
            '{"hook": "punchy 0-3s hook", "youtube_title": "high-CTR title under 60 chars", '
            '"description": "2 engaging sentences + pinned-comment question + 4 hashtags including #Shorts", '
            '"tags": "8-10 comma-separated SEO tags", '
            '"master_video_prompt": "One complete 55-second 9:16 multi-scene prompt with consistent character, timecodes, camera motion, voiceover, and SFX", '
            '"scenes": [{"scene_number": 1, "timecode": "0:00-0:05", "visual_style": "9:16 vertical, vibrant 3D animated", '
            '"image_prompt": "detailed still prompt (no text)", "video_motion_prompt": "camera + character motion", '
            '"voiceover_line": "15-20 word natural spoken line", "sfx_music_cue": "SFX and music cue"}]}\n'
            "Include 8 to 10 scenes totaling 50-58 seconds."
        )
        data = call_gemini_json(prompt, gemini_key)
        scenes = data.get("scenes")
        if not isinstance(scenes, list) or not 8 <= len(scenes) <= 10:
            scene_count = len(scenes) if isinstance(scenes, list) else 0
            raise RuntimeError(
                f"{short_id}: Gemini returned {scene_count} scenes; expected 8-10."
            )

        cal_ws.update_cell(row_idx, 1, short_id)
        cal_ws.update_cell(row_idx, 4, data.get("hook", ""))
        cal_ws.update_cell(row_idx, 5, "Scripting")
        cal_ws.update_cell(row_idx, 8, data.get("youtube_title", ""))
        cal_ws.update_cell(row_idx, 9, data.get("description", ""))
        cal_ws.update_cell(row_idx, 10, data.get("tags", ""))
        cal_ws.update_cell(row_idx, 12, data.get("master_video_prompt", ""))

        sb_ws.append_rows(
            [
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
            ],
            value_input_option="USER_ENTERED",
        )
        count += 1
    return count


def stage_generate_and_edit(ss: Any, gemini_key: str) -> int:
    """Stage 2 & 3: Generate scene visuals + voiceover and edit into videos/<ID>.mp4."""
    cal_ws = ss.worksheet(CALENDAR_TAB)
    sb_ws = ss.worksheet(STORYBOARD_TAB)
    cal_rows = cal_ws.get_all_values()
    sb_rows = sb_ws.get_all_values()
    if len(cal_rows) < 2 or len(sb_rows) < 2:
        return 0

    count = 0
    for row_idx, row in enumerate(cal_rows[1:], start=2):
        padded = row + [""] * max(0, 12 - len(row))
        short_id = padded[0].strip()
        status = padded[4].strip().lower()
        out_mp4 = os.path.join("videos", f"{short_id}.mp4")

        if status not in ("scripting", "generating / filming") or not short_id:
            continue
        if os.path.exists(out_mp4):
            cal_ws.update_cell(row_idx, 5, "Editing")
            continue

        scenes = [r for r in sb_rows[1:] if r and r[0].strip().lower() == short_id.lower()]
        if not scenes:
            continue
        if not 8 <= len(scenes) <= 10:
            raise RuntimeError(
                f"{short_id}: storyboard has {len(scenes)} scenes; expected 8-10."
            )

        print(f"[Stage 2-3: Generating & Editing] {short_id} ({len(scenes)} scenes)...")
        cal_ws.update_cell(row_idx, 5, "Generating / Filming")

        with tempfile.TemporaryDirectory() as tmp:
            img_paths = []
            voice_lines = []
            for idx, s in enumerate(scenes):
                img_prompt = s[5] if len(s) > 5 else ""
                vo_line = s[7] if len(s) > 7 else ""
                img_path = os.path.join(tmp, f"scene_{idx}.png")
                generate_scene_image(img_prompt, vo_line, idx + 1, img_path, gemini_key)
                img_paths.append(img_path)
                if vo_line.strip():
                    voice_lines.append(vo_line.strip())

            full_vo = " ".join(voice_lines) or (padded[3] or padded[7] or short_id)
            audio_path = os.path.join(tmp, "voiceover.mp3")
            audio_dur = generate_voiceover(full_vo, audio_path)

            cal_ws.update_cell(row_idx, 5, "Editing")
            final_dur = assemble_short_video(img_paths, audio_path, audio_dur, out_mp4)

        cal_ws.update_cell(row_idx, 5, "Scheduled")
        count += 1
        print(f"  -> Built {out_mp4} (audio {audio_dur:.1f}s -> video {final_dur:.1f}s)")
    return count


def youtube_service_for_expected_channel(
    token_path: str, expected_channel_id: str
) -> Any | None:
    if not token_path or not os.path.exists(token_path):
        return None
    if not expected_channel_id:
        raise RuntimeError(
            "YouTube publishing is blocked: set the YOUTUBE_EXPECTED_CHANNEL_ID "
            "repository variable to the intended channel's UC... ID."
        )

    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build

    scopes = [
        "https://www.googleapis.com/auth/youtube.upload",
        "https://www.googleapis.com/auth/youtube.readonly",
    ]
    creds = Credentials.from_authorized_user_file(token_path, scopes)
    if creds.expired:
        if not creds.refresh_token:
            raise RuntimeError("YouTube OAuth token expired and has no refresh token.")
        creds.refresh(Request())
        with open(token_path, "w", encoding="utf-8") as f:
            f.write(creds.to_json())
    if not creds.valid:
        raise RuntimeError("YouTube OAuth token is not valid; create a new token.")

    youtube = build("youtube", "v3", credentials=creds)
    response = youtube.channels().list(
        part="id,snippet", mine=True, maxResults=50
    ).execute()
    channels = response.get("items", [])
    actual_channels = ", ".join(
        f"{channel.get('snippet', {}).get('title', '(untitled)')} "
        f"({channel.get('id', 'unknown')})"
        for channel in channels
    ) or "(none)"
    if (
        len(channels) != 1
        or channels[0].get("id") != expected_channel_id
        or response.get("nextPageToken")
    ):
        raise RuntimeError(
            "YouTube upload blocked: OAuth resolves to "
            f"{actual_channels}; expected exactly channel {expected_channel_id}. "
            "Create YOUTUBE_TOKEN_JSON while signed into the intended channel."
        )

    print(
        f"Verified YouTube upload channel: "
        f"{channels[0].get('snippet', {}).get('title', '(untitled)')} "
        f"({expected_channel_id})"
    )
    return youtube


def stage_publish_videos(ss: Any, youtube: Any | None, privacy: str) -> int:
    """Stage 4: Upload 'Scheduled' Shorts with videos/<ID>.mp4 to YouTube and mark Published."""
    if youtube is None:
        return 0

    from googleapiclient.http import MediaFileUpload

    cal_ws = ss.worksheet(CALENDAR_TAB)
    rows = cal_ws.get_all_values()
    if len(rows) < 2:
        return 0

    count = 0

    for row_idx, row in enumerate(rows[1:], start=2):
        padded = row + [""] * max(0, 12 - len(row))
        short_id = padded[0].strip()
        status = padded[4].strip().lower()
        published_url = padded[10].strip()
        video_path = os.path.join("videos", f"{short_id}.mp4")

        if status not in ("scheduled", "editing") or published_url or not os.path.exists(video_path):
            continue

        title = (padded[7] or padded[1] or short_id).strip()[:100]
        description = padded[8].strip()
        tags = [t.strip() for t in padded[9].split(",") if t.strip()]

        print(f"[Stage 4: Publishing] {short_id} -> '{title}' ({privacy})...")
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
                "status": {"privacyStatus": privacy, "selfDeclaredMadeForKids": False},
            },
            media_body=media,
        )
        resp = None
        while resp is None:
            _, resp = req.next_chunk()

        url = f"https://www.youtube.com/shorts/{resp['id']}"
        cal_ws.update_cell(row_idx, 5, "Published")
        cal_ws.update_cell(row_idx, 11, url)
        count += 1
        print(f"  -> Published: {url}")
    return count


def main() -> int:
    sa_file = os.environ.get("GOOGLE_SERVICE_ACCOUNT_FILE", "service_account.json")
    gemini_key = os.environ.get("GEMINI_API_KEY", "")
    token_file = os.environ.get("YOUTUBE_TOKEN_JSON", "youtube_token.json")
    expected_channel_id = os.environ.get("YOUTUBE_EXPECTED_CHANNEL_ID", "").strip()
    privacy = os.environ.get("YOUTUBE_PRIVACY", "unlisted")

    if not os.path.exists(sa_file):
        print(f"Error: Service account file not found: {sa_file}", file=sys.stderr)
        return 1
    if not gemini_key:
        print("Error: GEMINI_API_KEY environment variable is required.", file=sys.stderr)
        return 1

    youtube = youtube_service_for_expected_channel(token_file, expected_channel_id)

    import gspread

    gc = gspread.service_account(filename=sa_file)
    ss = gc.open_by_key(CALENDAR_SHEET_ID)

    scripted = stage_script_ideas(ss, gemini_key)
    edited = stage_generate_and_edit(ss, gemini_key)
    published = stage_publish_videos(ss, youtube, privacy)
    print(f"Pipeline done: {scripted} scripted, {edited} generated/edited, {published} published.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
