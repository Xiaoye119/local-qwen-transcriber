"""Push-to-talk transcription for the foreground Windows application."""
import ctypes
import time


def run(engine, key, correct_text):
    import numpy as np
    import sounddevice as sd
    from pynput.keyboard import Controller

    user32 = ctypes.windll.user32
    user32.GetForegroundWindow.restype = ctypes.c_void_p
    keyboard = Controller()
    vk = 0x70 + key - 1
    print(f'Hold F{key} to record, release to transcribe. Ctrl+C exits.', flush=True)

    def pressed():
        return bool(user32.GetAsyncKeyState(vk) & 0x8000)

    while True:
        while not pressed():
            time.sleep(0.015)
        target = user32.GetForegroundWindow()
        frames = []
        print('Recording...', flush=True)

        def collect(data, frame_count, time_info, status):
            if status:
                print(status, flush=True)
            frames.append(data[:, 0].copy())

        with sd.InputStream(samplerate=16000, channels=1, dtype='float32', callback=collect):
            while pressed():
                time.sleep(0.015)
        if not frames:
            continue
        samples = np.concatenate(frames)
        if len(samples) < 2400:
            continue
        try:
            text = '\n'.join(record['text'] for record in engine.transcribe(samples)).strip()
            text = correct_text(text)
            if text:
                if target and user32.GetForegroundWindow() == target and not pressed():
                    keyboard.type(text.replace('\r', ' ').replace('\n', ' '))
                else:
                    print('Foreground changed or hotkey is held. Transcript:', flush=True)
                print(text, flush=True)
        except (ValueError, RuntimeError, OSError) as error:
            print(f'Dictation failed: {error}', flush=True)
        while pressed():
            time.sleep(0.015)
