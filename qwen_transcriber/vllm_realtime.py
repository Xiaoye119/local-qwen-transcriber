"""Windows microphone client for a local vLLM Realtime Qwen3-ASR service."""
import base64
from collections import deque
import json
import re
import time

from websockets.exceptions import WebSocketException
from websockets.sync.client import connect

from .dictation import BLOCK_SIZE, SAMPLE_RATE

MODEL_NAME = 'qwen17'
ASR_MARKER = re.compile(r'(?:language[ \t]+[A-Za-z][A-Za-z -]{0,40})?<asr_text>')
INCOMPLETE_MARKER = re.compile(r'(?:language(?:[ \t]+[A-Za-z -]{0,40})?(?:<[^>]{0,10})?|<asr[^>]{0,8})$')


def transcript(raw, *, preview=False):
    text = ASR_MARKER.sub('', raw)
    if preview:
        text = INCOMPLETE_MARKER.sub('', text)
    return text.strip()


class VllmRealtime:
    def __init__(self, port):
        self.url = f'ws://127.0.0.1:{port}/v1/realtime'

    def record(self, pressed, preview):
        import numpy as np
        import sounddevice as sd

        frames = deque()
        partial = ''
        displayed = ''

        def collect(data, frame_count, time_info, status):
            if status:
                print(status, flush=True)
            frames.append(data[:, 0].copy())

        try:
            with connect(self.url, proxy=None, open_timeout=5, close_timeout=1) as socket:
                def send(event, **fields):
                    socket.send(json.dumps({'type': event, **fields}))

                def receive(timeout):
                    event = json.loads(socket.recv(timeout=timeout))
                    if event['type'] == 'error':
                        raise RuntimeError(f"vLLM: {event['error']}")
                    return event

                def flush_frames():
                    samples = np.concatenate([frames.popleft() for _ in range(len(frames))])
                    pcm = (np.clip(samples, -1, 32767 / 32768) * 32768).astype('<i2')
                    send('input_audio_buffer.append', audio=base64.b64encode(pcm.tobytes()).decode('ascii'))
                    return len(samples)

                if receive(5)['type'] != 'session.created':
                    raise RuntimeError('Unexpected vLLM realtime handshake.')
                send('session.update', model=MODEL_NAME)
                send('input_audio_buffer.commit')
                sent = 0
                with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype='float32',
                                    blocksize=BLOCK_SIZE, callback=collect):
                    while pressed():
                        if preview:
                            preview.pump()
                        if len(frames) >= 5:
                            sent += flush_frames()
                        try:
                            event = receive(0)
                        except TimeoutError:
                            event = None
                        if event and event['type'] == 'transcription.delta' and event['delta']:
                            partial += event['delta']
                            text = transcript(partial, preview=True)
                            if text and text != displayed:
                                if preview:
                                    preview.show(text[-120:])
                                else:
                                    print(f'Preview: {text}', flush=True)
                                displayed = text
                        time.sleep(0.015)
                if frames:
                    sent += flush_frames()
                if sent < 2400:
                    return ''
                send('input_audio_buffer.commit', final=True)
                deadline = time.monotonic() + 20
                while time.monotonic() < deadline:
                    if preview:
                        preview.pump()
                    try:
                        event = receive(0.05)
                    except TimeoutError:
                        continue
                    if event['type'] == 'transcription.done':
                        return transcript(event['text'])
                raise RuntimeError('Timed out waiting for the final vLLM transcript.')
        except (WebSocketException, TimeoutError, OSError) as error:
            raise RuntimeError(f'Could not use the local vLLM realtime service: {error}') from error
        finally:
            if preview:
                preview.hide()
