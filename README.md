# Google  Sheet tutorial 
my firt tutorial github

## Shorts video generation

The pipeline uses Gemini image models for scene artwork. Image generation can be
rate-limited; if all configured models fail, the run stops instead of publishing
text-card fallback frames. Retry after the Gemini quota resets.

FFmpeg applies alternating zoom and pan motion to each image. Each scene's
caption and clip duration follow that scene's generated voiceover, so the video
does not add silence to reach a fixed minimum length. An original ambient music
bed is synthesized locally and mixed quietly under the narration.
