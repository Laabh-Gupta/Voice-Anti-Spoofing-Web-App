const base = process.env.REACT_APP_BACKEND_URL || 'http://127.0.0.1:8000';
const publicSpace = window.location.hostname === 'voiceantispoofing.netlify.app'
  ? 'https://laabhgupta-trace-anti-spoofing.hf.space' : '';
const space = (process.env.REACT_APP_SPACE_URL || publicSpace).replace(/\/+$/, '');
export const hosted = Boolean(space);
const unavailable = 'The free detector is busy or unavailable. Try again later or run Trace locally.';

function encode(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error('Could not read this file.'));
    reader.onload = () => resolve(reader.result.split(',')[1]);
    reader.readAsDataURL(file);
  });
}

async function queuedAnalysis(file, signal) {
  const endpoint = space + '/gradio_api/call/analyze';
  const content = await encode(file);
  const response = await fetch(endpoint, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, signal,
    body: JSON.stringify({ data: ['file', content, file.name] }),
  });
  if (!response.ok) throw new Error(response.status === 413 ? 'Try a smaller file.' : unavailable);
  const { event_id: id } = await response.json();
  if (!id) throw new Error(unavailable);
  const events = await fetch(endpoint + '/' + encodeURIComponent(id), { signal });
  if (!events.ok) throw new Error(unavailable);
  // Gradio closes the event stream after completion. Ignore queue heartbeats.
  for (const block of (await events.text()).split(/\r?\n\r?\n/)) {
    if (!/^event: *complete\s*$/m.test(block)) continue;
    const line = block.match(/^data: *(.*)$/m);
    const result = line && JSON.parse(line[1])?.[0];
    if (result?.error) throw new Error(result.error);
    if (result?.verdict && Number.isFinite(result.ai_score)) return result;
  }
  throw new Error(unavailable);
}

export async function analyze(file, signal) {
  if (file.size > 12 * 1024 ** 2) throw new Error('Select a file up to 12 MB.');
  if (!/\.(wav|mp3|flac)$/i.test(file.name)) throw new Error('Select WAV, MP3 or FLAC audio.');
  if (hosted) return queuedAnalysis(file, signal);
  const body = new FormData();
  body.append('file', file);
  const response = await fetch(base + '/predict/', { method: 'POST', body, signal });
  const data = await response.json();
  if (!response.ok) {
    throw new Error(typeof data.detail === 'string' ? data.detail : 'Check your upload and try again.');
  }
  return data;
}
