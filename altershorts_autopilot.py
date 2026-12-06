#!/usr/bin/env python3
"""
Altershorts (@Altershorts-d9k) — End-to-End Continuous YouTube Shorts Pipeline

Runs all stages automatically on a schedule (e.g., GitHub Actions):
  1. SCRIPTING  (Idea -> Scripting):
     Uses viral Shorts / social media retention frameworks to generate a ~50-58s
     script (130-150 words across 8-10 scenes), Hook, high-CTR YouTube Title,
     SEO Description & Hashtags, Tags, Master Video Prompt, and Storyboard.
  2. GENERATING & EDITING  (Scripting -> Scheduled):
     Generates 9:16 AI scene images (Gemini Image API -> optional Hugging Face Flux),
     synchronizes each scene caption with its edge-tts voiceover, and adds visible
     Ken Burns motion plus an original synthesized music bed using ffmpeg.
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
import math
import os
import struct
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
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
    """Generate a 9:16 AI image with Gemini or optional Hugging Face Flux."""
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

    failures = []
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
            failures.append(f"{model}: response contained no image data")
        except Exception as exc:
            print(f"  [Image {model} skipped] {exc}")
            failures.append(f"{model}: {exc}")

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
            if not (
                img_bytes.startswith(b"\x89PNG\r\n\x1a\n")
                or img_bytes.startswith(b"\xff\xd8")
            ):
                raise RuntimeError("Hugging Face returned data that is not a PNG or JPEG image")
            with open(out_path, "wb") as f:
                f.write(img_bytes)
            overlay_shorts_caption(out_path, caption)
            print(f"  [Hugging Face Flux] Generated AI image for Scene {scene_num}")
            return
        except Exception as exc:
            print(f"  [HuggingFace skipped] {exc}")
            failures.append(f"Hugging Face Flux: {exc}")

    details = "; ".join(failures) or "No image provider is available."
    raise RuntimeError(
        f"No image provider generated artwork for scene {scene_num}; "
        f"refusing to build or publish a text-card video. {details}"
    )


async def _synthesize_tts(text: str, out_mp3: str) -> None:
    import edge_tts

    # Keep every scene line at a natural speaking pace.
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
    duration = float(probe.stdout.strip())
    if duration <= 0:
        raise RuntimeError(f"Voiceover has an invalid duration: {duration}")
    return duration


def generate_background_music(duration: float, out_wav: str) -> None:
    """Create an original ambient music bed without external tracks or dependencies."""
    sample_rate = 22050
    chords = [
        (130.81, 164.81, 196.00),
        (110.00, 130.81, 164.81),
        (87.31, 110.00, 130.81),
        (98.00, 123.47, 146.83),
    ]
    frame_count = int(duration * sample_rate)
    with wave.open(out_wav, "wb") as music:
        music.setnchannels(2)
        music.setsampwidth(2)
        music.setframerate(sample_rate)
        for start in range(0, frame_count, 4096):
            chunk = bytearray()
            for frame in range(start, min(start + 4096, frame_count)):
                t = frame / sample_rate
                chord_position = t % 4
                chord_index = int(t // 4) % len(chords)
                chord = chords[chord_index]
                fade_in = min(1.0, t / 1.25)
                fade_out = min(1.0, max(0.0, (duration - t) / 1.5))
                pulse = 0.86 + 0.14 * math.sin(2 * math.pi * 0.25 * t)
                tone = sum(math.sin(2 * math.pi * note * t) for note in chord) / len(chord)
                if chord_position > 3.5:
                    next_chord = chords[(chord_index + 1) % len(chords)]
                    next_tone = sum(
                        math.sin(2 * math.pi * note * t) for note in next_chord
                    ) / len(next_chord)
                    blend = (chord_position - 3.5) / 0.5
                    tone = tone * (1 - blend) + next_tone * blend
                sample = int(
                    max(-1.0, min(1.0, tone * fade_in * fade_out * pulse * 0.18))
                    * 32767
                )
                chunk.extend(struct.pack("<hh", sample, sample))
            music.writeframesraw(chunk)


def assemble_short_video(
    image_paths: list[str],
    audio_paths: list[str],
    scene_durations: list[float],
    out_mp4: str,
) -> float:
    """Create moving scene clips synchronized to narration, captions, and music."""
    if not image_paths or not (
        len(image_paths) == len(audio_paths) == len(scene_durations)
    ):
        raise ValueError("Each scene must have one image, one voiceover, and one duration.")

    target_duration = sum(scene_durations)
    if target_duration <= 0:
        raise ValueError(f"Video duration must be positive, got {target_duration}.")

    os.makedirs(os.path.dirname(out_mp4) or ".", exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        clip_paths = []
        for idx, (img_path, duration) in enumerate(zip(image_paths, scene_durations)):
            clip = os.path.join(tmp, f"scene_{idx}.mp4")
            frames = max(1, int(duration * 30))
            zoom_step = 0.22 / frames
            if idx % 2 == 0:
                zoom = (
                    f"zoompan=z='min(1+on*{zoom_step:.8f},1.22)':d=1:"
                    f"x='(iw-iw/zoom)*min(on/{frames},1)':"
                    "y='ih/2-(ih/zoom/2)':s=1080x1920:fps=30"
                )
            else:
                zoom = (
                    f"zoompan=z='max(1,1.22-on*{zoom_step:.8f})':d=1:"
                    "x='iw/2-(iw/zoom/2)':"
                    f"y='(ih-ih/zoom)*min(on/{frames},1)':s=1080x1920:fps=30"
                )

            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loop",
                    "1",
                    "-framerate",
                    "30",
                    "-i",
                    img_path,
                    "-vf",
                    f"scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,{zoom}",
                    "-t",
                    f"{duration:.3f}",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-an",
                    clip,
                ],
                check=True,
                capture_output=True,
            )
            clip_paths.append(clip)

        def write_concat_file(paths: list[str], name: str) -> str:
            concat_path = os.path.join(tmp, name)
            with open(concat_path, "w", encoding="utf-8") as f:
                for path in paths:
                    safe_path = os.path.abspath(path).replace("\\", "/").replace("'", "\\'")
                    f.write(f"file '{safe_path}'\n")
            return concat_path

        video_concat = write_concat_file(clip_paths, "video_concat.txt")
        audio_concat = write_concat_file(audio_paths, "audio_concat.txt")
        video_path = os.path.join(tmp, "video.mp4")
        voiceover_path = os.path.join(tmp, "voiceover.m4a")
        music_path = os.path.join(tmp, "music.wav")
        mixed_audio_path = os.path.join(tmp, "mixed_audio.m4a")

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                video_concat,
                "-c",
                "copy",
                video_path,
            ],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                audio_concat,
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                voiceover_path,
            ],
            check=True,
            capture_output=True,
        )
        generate_background_music(target_duration, music_path)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                voiceover_path,
                "-i",
                music_path,
                "-filter_complex",
                "[1:a]volume=0.30[music];"
                "[0:a][music]amix=inputs=2:duration=first:dropout_transition=1:normalize=0[aout]",
                "-map",
                "[aout]",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                mixed_audio_path,
            ],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                video_path,
                "-i",
                mixed_audio_path,
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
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
        cal_ws.update_cell(row_idx, 1, short_id)
        cal_ws.update_cell(row_idx, 4, data.get("hook", ""))
        cal_ws.update_cell(row_idx, 5, "Scripting")
        cal_ws.update_cell(row_idx, 8, data.get("youtube_title", ""))
        cal_ws.update_cell(row_idx, 9, data.get("description", ""))
        cal_ws.update_cell(row_idx, 10, data.get("tags", ""))
        cal_ws.update_cell(row_idx, 12, data.get("master_video_prompt", ""))

        scenes = data.get("scenes", [])
        if scenes:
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

        print(f"[Stage 2-3: Generating & Editing] {short_id} ({len(scenes)} scenes)...")
        cal_ws.update_cell(row_idx, 5, "Generating / Filming")

        with tempfile.TemporaryDirectory() as tmp:
            img_paths = []
            audio_paths = []
            scene_durations = []
            for idx, s in enumerate(scenes):
                img_prompt = s[5] if len(s) > 5 else ""
                vo_line = s[7] if len(s) > 7 else ""
                if not img_prompt.strip() or not vo_line.strip():
                    raise RuntimeError(
                        f"{short_id}: storyboard scene {idx + 1} needs an image prompt "
                        "and a voiceover line so visuals and captions can stay synchronized."
                    )

                img_path = os.path.join(tmp, f"scene_{idx}.png")
                generate_scene_image(img_prompt, vo_line, idx + 1, img_path, gemini_key)
                img_paths.append(img_path)
                audio_path = os.path.join(tmp, f"voiceover_{idx}.mp3")
                scene_durations.append(generate_voiceover(vo_line.strip(), audio_path))
                audio_paths.append(audio_path)

            cal_ws.update_cell(row_idx, 5, "Editing")
            final_dur = assemble_short_video(
                img_paths, audio_paths, scene_durations, out_mp4
            )

        cal_ws.update_cell(row_idx, 5, "Scheduled")
        count += 1
        print(
            f"  -> Built {out_mp4} with synchronized voice and captions "
            f"({final_dur:.1f}s total)"
        )
    return count


def stage_publish_videos(ss: Any, token_path: str, privacy: str) -> int:
    """Stage 4: Upload 'Scheduled' Shorts with videos/<ID>.mp4 to YouTube and mark Published."""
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
    privacy = os.environ.get("YOUTUBE_PRIVACY", "unlisted")

    if not os.path.exists(sa_file):
        print(f"Error: Service account file not found: {sa_file}", file=sys.stderr)
        return 1
    if not gemini_key:
        print("Error: GEMINI_API_KEY environment variable is required.", file=sys.stderr)
        return 1

    import gspread

    gc = gspread.service_account(filename=sa_file)
    ss = gc.open_by_key(CALENDAR_SHEET_ID)

    scripted = stage_script_ideas(ss, gemini_key)
    edited = stage_generate_and_edit(ss, gemini_key)
    published = stage_publish_videos(ss, token_file, privacy)
    print(f"Pipeline done: {scripted} scripted, {edited} generated/edited, {published} published.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
