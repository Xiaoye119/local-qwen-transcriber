"""Loopback transport for the resident GPU ASR engines."""
import argparse
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
from pathlib import Path
import uuid
import wave

import numpy as np

SAMPLE_RATE = 16000


def request(port, path, body, content_type):
    conn = HTTPConnection('127.0.0.1', port, timeout=90)
    try:
        conn.request('POST', path, body, {'Content-Type': content_type})
        with conn.getresponse() as response:
            data = response.read().decode('utf-8')
            if response.status != 200:
                raise RuntimeError(f'转写服务返回 HTTP {response.status}。{data[:350]}')
            return json.loads(data)
    finally:
        conn.close()


def audio_ranges(samples, max_seconds):
    span = max_seconds * SAMPLE_RATE
    start = 0
    while start < len(samples):
        end = min(start + span, len(samples))
        if end < len(samples):
            # Prefer a pause near the limit. All samples remain in the output ranges.
            tail = samples[end - 2 * SAMPLE_RATE:end].reshape(-1, 1600)
            end -= 2 * SAMPLE_RATE - (int(np.argmin(np.mean(tail * tail, axis=1))) * 1600 + 800)
        yield start, end
        start = end


def qwen_file(port, samples):
    from .vllm_realtime import transcript

    boundary = uuid.uuid4().hex
    fields = b''.join(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode('ascii')
        for key, value in (('model', 'qwen17'), ('language', 'zh'), ('response_format', 'json'), ('temperature', '0'))
    )
    wave_buffer = io.BytesIO()
    with wave.open(wave_buffer, 'wb') as audio:
        audio.setparams((1, 2, SAMPLE_RATE, 0, 'NONE', 'not compressed'))
        pcm = np.clip(samples * 32768, -32768, 32767).astype('<i2')
        audio.writeframes(pcm.tobytes())
    header = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="audio.wav"\r\n'
              'Content-Type: audio/wav\r\n\r\n').encode('ascii')
    data = request(port, '/v1/audio/transcriptions',
                   fields + header + wave_buffer.getvalue() + f'\r\n--{boundary}--\r\n'.encode('ascii'),
                   f'multipart/form-data; boundary={boundary}')
    return transcript(data['text'])


class ResidentASR:
    def __init__(self, port, model):
        self.port = port
        self.model = model

    def transcribe(self, samples, *, preview=False):
        results = []
        for start, end in audio_ranges(samples, 20 if self.model == 'qwen17' else 60):
            audio = samples[start:end]
            if self.model == 'qwen17':
                results.append({'start': start / SAMPLE_RATE, 'end': end / SAMPLE_RATE,
                                'text': qwen_file(self.port, audio)})
            else:
                path = '/preview' if preview else '/transcribe'
                chunks = request(self.port, path, audio.astype('<f4', copy=False).tobytes(),
                                 'application/octet-stream')
                offset = start / SAMPLE_RATE
                results.extend(dict(chunk, start=chunk['start'] + offset, end=chunk['end'] + offset)
                               for chunk in chunks)
        return results


def serve(port, checkpoint):
    from .whisper import WhisperTranscriber

    engine = WhisperTranscriber(checkpoint, 'cuda')
    engine.warm_up()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body):
            data = json.dumps(body, ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            try:
                self.wfile.write(data)
            except OSError:
                pass

        def do_GET(self):
            self.reply(200, {'device': 'cuda'}) if self.path == '/health' else self.send_error(404)

        def do_POST(self):
            if self.path not in ('/preview', '/transcribe'):
                self.send_error(404)
                return
            try:
                size = int(self.headers.get('Content-Length', '-1'))
                if size <= 0 or size > 60 * SAMPLE_RATE * 4 or size % 4:
                    self.reply(400, {'error': 'Invalid float32 audio length'})
                    return
                samples = np.frombuffer(self.rfile.read(size), dtype='<f4').copy()
                self.reply(200, engine.transcribe(samples, preview=self.path == '/preview'))
            except (ValueError, OSError, RuntimeError) as exc:
                self.reply(500, {'error': str(exc)})

    with HTTPServer(('127.0.0.1', port), Handler) as server:
        server.serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    serve(args.port, args.checkpoint)
