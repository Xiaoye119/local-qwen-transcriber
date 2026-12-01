"""Extract 16 kHz mono samples from audio or video."""
from pathlib import Path

import av
import numpy as np


def decode_audio(path, audio_track=0):
    resampler = av.AudioResampler(format='fltp', layout='mono', rate=16000)
    buffers = []
    source = str(path) if isinstance(path, Path) else path
    with av.open(source) as container:
        if not 0 <= audio_track < len(container.streams.audio):
            raise ValueError(f'No audio track {audio_track} in the input.')
        for frame in container.decode(audio=audio_track):
            buffers.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(frame))
        buffers.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(None))
    if not buffers:
        raise ValueError('The selected audio stream contains no decoded samples.')
    return np.concatenate(buffers)
