# Google  Sheet tutorial 
my firt tutorial github

## Shorts video generation

The pipeline uses Gemini for scene artwork and can fall back to Hugging Face Flux
when the optional `HF_TOKEN` Actions secret is configured. These free-tier
providers can have rate limits; if neither returns a valid image, the run stops
instead of publishing text-card fallback frames.

FFmpeg applies alternating zoom and pan motion to each image. Each scene's
caption and clip duration follow that scene's generated voiceover, so the video
does not add silence to reach a fixed minimum length. An original ambient music
bed is synthesized locally and mixed quietly under the narration.
