# Voice detector interface

Start the [standalone voice backend](../README.md#run-locally). Use Node 22 and run these commands in this folder.

```sh
npm ci
npm start
```

Open [localhost:3000](http://localhost:3000). Mono or stereo WAV, MP3 and FLAC speech recordings lasting 1–180 seconds. Silent clips are rejected. Select one file up to 12 MiB. The browser submits a multipart `file` to `POST /predict/`. The interface shows the AI signal or explains an inconclusive result. A score cannot verify authenticity.

On Netlify, `REACT_APP_SPACE_URL` selects the shared Trace Gradio queue. The voice-only production hostname also defaults to the public Space. Avoid confidential recordings.

The default local API is `http://127.0.0.1:8000`. To change it, put `REACT_APP_BACKEND_URL` in `.env.local` without a trailing slash and restart or rebuild. Keep secrets out of client variables. Run `npm run build` to generate `build/`. The backend can serve that folder on restart.

For links and the other input types, use [Trace](https://github.com/Laabh-Gupta/Anti-Spoofing).
