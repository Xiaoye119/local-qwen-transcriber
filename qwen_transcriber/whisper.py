"""Whisper Turbo through faster-whisper, with a shared model for preview and final output."""
import os
from pathlib import Path
import sys

MODEL = 'large-v3-turbo'
REVISION = '0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf'
SIMPLIFIED_CHINESE = '\u4ee5\u4e0b\u662f\u666e\u901a\u8bdd\uff0c\u4f7f\u7528\u7b80\u4f53\u4e2d\u6587\u8f6c\u5199\u3002'
MODEL_FILES = ('model.bin', 'config.json', 'tokenizer.json', 'vocabulary.json', 'preprocessor_config.json')


class WhisperTranscriber:
    def __init__(self, checkpoint=None, device='cuda'):
        self.dll_handles = []
        if os.name == 'nt' and device == 'cuda':
            nvidia = Path(sys.prefix) / 'Lib' / 'site-packages' / 'nvidia'
            for package in ('cublas', 'cuda_nvrtc', 'cudnn'):
                directory = nvidia / package / 'bin'
                if directory.is_dir():
                    self.dll_handles.append(os.add_dll_directory(str(directory)))
                    os.environ['PATH'] = str(directory) + os.pathsep + os.environ.get('PATH', '')

        from faster_whisper import WhisperModel
        from faster_whisper.utils import download_model
        from huggingface_hub.errors import LocalEntryNotFoundError

        if checkpoint is None:
            try:
                checkpoint = download_model(MODEL, revision=REVISION, local_files_only=True)
            except LocalEntryNotFoundError:
                pass
            if checkpoint is None or not all((Path(checkpoint) / name).is_file() for name in MODEL_FILES):
                print('Downloading Whisper large-v3-turbo weights on first use...', file=sys.stderr, flush=True)
                checkpoint = download_model(MODEL, revision=REVISION)
        else:
            checkpoint = Path(checkpoint).resolve(strict=True)
            if not (checkpoint / 'model.bin').is_file():
                raise ValueError('Whisper checkpoint must be a CTranslate2 model directory containing model.bin.')

        self.model = WhisperModel(str(checkpoint), device=device, local_files_only=True,
                                  compute_type='float16' if device == 'cuda' else 'int8', cpu_threads=4)

    def transcribe(self, samples, *, preview=False):
        segments, _ = self.model.transcribe(
            samples, language='zh', beam_size=1 if preview else 5, vad_filter=True,
            condition_on_previous_text=False, initial_prompt=SIMPLIFIED_CHINESE,
        )
        return [{'start': segment.start, 'end': segment.end, 'text': segment.text.strip()}
                for segment in segments]

    def warm_up(self):
        """Initialize GPU kernels before the first hotkey press."""
        import numpy as np

        segments, _ = self.model.transcribe(
            np.zeros(16000, dtype=np.float32), language='zh', beam_size=1,
            vad_filter=False, max_new_tokens=2,
        )
        for _ in segments:
            pass
