# Local media routing through LiteLLM

These aliases are DB-stored LiteLLM deployments (Models & Endpoints → Add Model
in the LiteLLM UI), not entries in `LiteLLM/config.yaml`.
State as of 2026-10-12 (checked via `/v1/models`): `tts-realtime`,
`tts-background` and `ocr-background` are live; `stt-realtime` is **not**
registered — Open WebUI transcribes through the existing `local-stt` alias.
Recreate a missing alias through the UI.

| Public alias | Backend model | Backend API base | Mode |
|---|---|---|---|
| `stt-realtime` | `openai/parakeet-tdt-0.6b-v3` | `http://192.168.178.8:8090/v1` | `audio_transcription` |
| `tts-realtime` | `openai/tts-1` | `http://192.168.178.8:7890/v1` | `audio_speech` |
| `tts-background` | `openai/tts-1` | `http://192.168.178.8:7890/v1` | `audio_speech` |
| `ocr-background` | `openai/baidu/Unlimited-OCR` | `http://192.168.178.8:8098/v1` | `chat` |

The backend services require no authentication. Their configured
`local-no-auth` value is an SDK placeholder, not a credential.
GUI-created database registrations survive restarts; these entries are not duplicated in
the private YAML configuration. Avoid adding a second deployment there.

## Client settings

Use `http://192.168.178.8:4000/v1` as the OpenAI client base URL and select the
public alias from the table. Use the existing `P0-Realtime` virtual key for
STT and voice TTS; use `P4-Background` for OCR and audiobook TTS.
The existing keys permit all models, including these aliases once recreated. Configure clients with their
existing securely stored key values.

| Operation | Alias | HTTP endpoint |
|---|---|---|
| Upload audio for transcription | `stt-realtime` | `/v1/audio/transcriptions` |
| Generate spoken replies | `tts-realtime` | `/v1/audio/speech` |
| Generate audiobook segments | `tts-background` | `/v1/audio/speech` |
| Send an image and OCR instruction | `ocr-background` | `/v1/chat/completions` |

Transcription uses multipart file uploads. Speech requests must retain the
backend's supported voice and output-format settings.

Open WebUI: set Admin → Settings → Audio → TTS additional parameters to
`{"response_format": "mp3"}`. Without it the backend returns a streaming WAV
whose header declares an unknown length (`0xFFFFFFFF`), which LiteLLM labels
`audio/mpeg`; browsers can hang on it. With `mp3` the file is finite and
correctly typed. Keep audiobook requests
in short segments so later admission control can defer the next segment.

## Verification and limits

Synthetic checks passed: both TTS aliases returned WAV audio, STT transcribed
the test phrase, and OCR recognized `TEST 123`. A speech request with
`stream: true`, `response_format: pcm`, and `chunk_size: 4` also returned audio
through LiteLLM. This is a compatibility smoke check, not an end-to-end voice
latency measurement.

Alias names and virtual-key priorities do not automatically prioritize GPU
compute. The existing SGLang priority hook applies to its LLM aliases only.
Separate OCR/STT/TTS processes still share the GPU without coordinated admission;
the proposed voice activity lease and OCR gate are not implemented.

## Maintenance and rollback

To change a backend port or served model, edit its database deployment in the
LiteLLM UI. Keep the public alias stable so clients need no change; changing a
backend base URL alone does not reconfigure the service's listening port.

Rollback: disable only `stt-realtime`, `tts-realtime`, `tts-background`, and
`ocr-background` in the LiteLLM UI. Restore clients' previous direct backend
settings if needed. No deletion is required.
