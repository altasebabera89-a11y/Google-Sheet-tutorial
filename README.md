# Altershorts Shorts Pipeline

The GitHub Actions workflow generates Shorts from the `Content Calendar` and
publishes videos marked `Scheduled`.

## Required GitHub Actions configuration

Add these repository secrets under **Settings > Secrets and variables > Actions**:

- `GOOGLE_SERVICE_ACCOUNT_JSON`
- `GEMINI_API_KEY`
- `YOUTUBE_TOKEN_JSON` (OAuth JSON created for the intended YouTube channel)

Add the `YOUTUBE_EXPECTED_CHANNEL_ID` repository variable with the intended
channel's `UC...` ID. Publishing is blocked unless the OAuth token resolves to
that exact channel. Regenerate `YOUTUBE_TOKEN_JSON` after signing in to the
intended channel; the token needs both upload and read-only YouTube scopes.

The `HF_TOKEN` secret is optional and enables the Hugging Face image fallback.
The service account must have Editor access to the spreadsheet configured in
`.github/workflows/altershorts_autopilot.yml`.
