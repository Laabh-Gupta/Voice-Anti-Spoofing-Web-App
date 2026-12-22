# Voice Anti-Spoofing Web App

The [FastAPI service](audio_app/main.py) and [React interface](audio-classifier-frontend/) check speech with the compact CNN from the [voice training project](https://github.com/Laabh-Gupta/Voice_Anti_Spoofing_System). The checkpoint ships in [audio_app/voice](audio_app/voice/). Set `VOICE_CHECKPOINT` to an absolute path to test a compatible model.

## What changed

The detector converts audio to mono at 16 kHz, samples two-second windows across the recording, skips silence and averages model scores. The previous deployment used the first four seconds with the baseline CNN. The [old checkpoints](https://huggingface.co/LaabhGupta/voice-antispoofing) belong to that earlier experiment. The [voice-only site](https://voiceantispoofing.netlify.app/) now sends uploads to the same public queue as [Trace](https://anti-spoofing.netlify.app/).

| FoR test set | Baseline balanced accuracy | Compact CNN |
|---|---:|---:|
| Original, 4,634 clips | 71.23% | 80.24% |
| Re-recorded, 816 clips | 50.74% | 59.44% |

The new model missed 309 of 408 fake re-recordings. A weak signal cannot rule out synthetic speech. These figures use a forced 0.5 threshold. See the [evaluation and reproduction instructions](https://github.com/Laabh-Gupta/Anti-Spoofing/blob/main/EVALUATION.md) for the confusion counts and limitations.

The [Render blueprint](render.yaml) is an optional free-plan configuration for the standalone service. The combined app uses Hugging Face. The blueprint does not guarantee enough memory for PyTorch on every host. [MIT license](LICENSE).

## Run locally

Use Python 3.12 or 3.13 and Node 22. From the repository root create a virtual environment with `python -m venv .venv`, activate it and run the following for CPU inference.

```sh
python -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r audio_app/requirements.txt
python -m uvicorn main:app --app-dir audio_app --host 127.0.0.1 --port 8000
```

The bundled weights work offline. Follow the [frontend instructions](audio-classifier-frontend/README.md) in a second terminal. For a frontend on a different origin, set `ALLOWED_ORIGINS` to the comma-separated allowed origins before starting the server.

## API

Mono or stereo WAV, MP3 and FLAC speech recordings lasting 1–180 seconds. Silent clips are rejected. Uploads are limited to 12 MiB. Use multipart field `file` with `POST /predict/` or `POST /predict/voice`. Use `GET /health` for status and [the API docs](http://127.0.0.1:8000/docs) to try requests.

`POST /predict/link` accepts JSON with a `url` for a public HTTPS direct file without redirects. Display `verdict` and `reason` before interpreting `ai_score`. The score is uncalibrated. The older `predicted_class` and `confidence` fields reflect the winning class even for an inconclusive input.

For all three detectors, see [Trace](https://github.com/Laabh-Gupta/Anti-Spoofing) and its [public inference service](https://huggingface.co/spaces/LaabhGupta/trace-anti-spoofing). Use local inference for sensitive files.
