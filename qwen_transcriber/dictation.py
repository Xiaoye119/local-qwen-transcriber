"""Push-to-talk transcription for the foreground Windows application."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import ctypes
import time


SAMPLE_RATE = 16000
BLOCK_SIZE = 320
PREVIEW_INTERVAL = SAMPLE_RATE
PREVIEW_WINDOW = 12 * SAMPLE_RATE


def record(engine, pressed, preview, stream):
    """Capture the entire utterance while at most one preview decode is running."""
    import numpy as np
    import sounddevice as sd

    frames = []
    captured = 0
    next_preview = PREVIEW_INTERVAL
    future = None
    last_text = ''

    def collect(data, frame_count, time_info, status):
        nonlocal captured
        if status:
            print(status, flush=True)
        frames.append(data[:, 0].copy())
        captured += frame_count

    worker = ThreadPoolExecutor(max_workers=1) if stream else nullcontext()
    with worker as executor:
        try:
            with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype='float32',
                                blocksize=BLOCK_SIZE, callback=collect):
                while pressed():
                    if preview:
                        preview.pump()
                    if future is not None and future.done():
                        try:
                            text = ''.join(item['text'] for item in future.result()).strip()
                            if text and text != last_text:
                                if preview:
                                    preview.show(text[-120:])
                                else:
                                    print(f'Preview: {text}', flush=True)
                                last_text = text
                        except (ValueError, RuntimeError, OSError) as error:
                            print(f'Preview failed: {error}', flush=True)
                            executor = None
                        future = None
                    ready = captured
                    if executor is not None and future is None and ready >= next_preview:
                        tail = np.concatenate(frames[-(PREVIEW_WINDOW // BLOCK_SIZE + 1):])[-PREVIEW_WINDOW:]
                        future = executor.submit(engine.transcribe, tail, preview=True)
                        next_preview = ready + PREVIEW_INTERVAL
                    time.sleep(0.015)
        finally:
            if preview:
                preview.hide()
            if future is not None:
                future.cancel()
    # The preview worker has stopped before the final decode uses the model.
    return np.concatenate(frames) if frames else np.empty(0, dtype=np.float32)


def run(engine, key, correct_text, *, stream=False, vllm_realtime=False, emit=None):
    from pynput.keyboard import Controller

    user32 = ctypes.windll.user32
    user32.GetForegroundWindow.restype = ctypes.c_void_p
    keyboard = Controller()
    vk = 0x70 + key - 1
    preview = None
    if stream:
        try:
            from .preview import Preview
        except ImportError as error:
            print(f'Preview window unavailable, using terminal: {error}', flush=True)
        else:
            from tkinter import TclError
            try:
                preview = Preview(user32)
            except (TclError, OSError) as error:
                print(f'Preview window unavailable, using terminal: {error}', flush=True)
    behavior = 'preview while held, release to insert' if stream else 'release to transcribe'
    if emit:
        emit('ready', key=key)
    else:
        print(f'Hold F{key} to record, {behavior}. Ctrl+C exits.', flush=True)

    def pressed():
        return bool(user32.GetAsyncKeyState(vk) & 0x8000)

    try:
        while True:
            while not pressed():
                if preview:
                    preview.pump()
                time.sleep(0.015)
            target = user32.GetForegroundWindow()
            if emit:
                emit('recording')
            else:
                print('Recording...', flush=True)
            try:
                if preview:
                    preview.show('正在听写…')
                if vllm_realtime:
                    text = engine.record(pressed, preview)
                else:
                    samples = record(engine, pressed, preview, stream)
                    text = ('\n'.join(item['text'] for item in engine.transcribe(samples)).strip()
                            if len(samples) >= 2400 else '')
                if text:
                    text = correct_text(text)
                if text:
                    inserted = bool(target and user32.GetForegroundWindow() == target and not pressed())
                    if inserted:
                        keyboard.type(text.replace('\r', ' ').replace('\n', ' '))
                    if emit:
                        emit('result', text=text, inserted=inserted)
                    elif not inserted:
                        print('Foreground changed or hotkey is held. Transcript:', flush=True)
                    if not emit:
                        print(text, flush=True)
                elif emit:
                    emit('ready', key=key)
            except (ValueError, RuntimeError, OSError) as error:
                if emit:
                    emit('error', text=str(error))
                else:
                    print(f'Dictation failed: {error}', flush=True)
            while pressed():
                time.sleep(0.015)
    finally:
        if preview:
            preview.close()
