"""Decode and transcribe local media with Qwen3-ASR or Fun-ASR-Nano."""
import os
from pathlib import Path

import av
import numpy as np
import torch

# Transformers may read this setting while importing.
if os.name == 'nt':
    os.environ.setdefault('HF_DEACTIVATE_ASYNC_LOAD', '1')

from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq, Qwen3ASRForConditionalGeneration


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


def audio_ranges(audio, seconds):
    """Keep every sample; favor a quiet 250 ms interval near each chunk end."""
    limit = round(seconds * 16000)
    if limit < 16000:
        raise ValueError('--chunk-seconds must be at least 1')
    start = 0
    while start < len(audio):
        end = min(start + limit, len(audio))
        if end < len(audio) and limit >= 160000:
            search_start = end - 5 * 16000
            block = audio[search_start:end].reshape(-1, 4000)
            quietest = int(np.argmin(np.mean(block * block, axis=1)))
            end = search_start + quietest * 4000 + 2000
        yield start, end
        start = end


MODELS = {
    'qwen17': ('Qwen/Qwen3-ASR-1.7B-hf', 'bcd2b5b7f32b480ab5790554cfa8347f246a14f3', 60),
    'qwen06': ('Qwen/Qwen3-ASR-0.6B-hf', '7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c', 60),
    'fun-nano': ('FunAudioLLM/Fun-ASR-Nano-2512-hf', 'd93b302ee7fd505e1b3576120fc142fc6f7820e1', 30),
}


class Transcriber:
    def __init__(self, model='qwen17', checkpoint=None, device='cuda', chunk_seconds=None):
        repo, revision, default_chunk = MODELS[model]
        torch.set_num_threads(4)
        if device == 'cuda' and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
            raise RuntimeError('CUDA BF16 is unavailable. Use --device cpu or install a CUDA build of PyTorch.')
        self.device = 'cuda:0' if device == 'cuda' else 'cpu'
        self.dtype = torch.bfloat16 if device == 'cuda' else torch.float32
        self.qwen = model != 'fun-nano'
        self.chunk_seconds = default_chunk if chunk_seconds is None else chunk_seconds
        self.model_name = model
        self.checkpoint = str(Path(checkpoint).resolve(strict=True)) if checkpoint else repo
        self.revision = revision if checkpoint is None else None
        options = {'local_files_only': checkpoint is not None, 'trust_remote_code': False}
        if self.revision:
            options['revision'] = self.revision
        self.processor = AutoProcessor.from_pretrained(self.checkpoint, **options)
        model_class = Qwen3ASRForConditionalGeneration if self.qwen else AutoModelForSpeechSeq2Seq
        self.model = model_class.from_pretrained(
            self.checkpoint, dtype=self.dtype, device_map=self.device,
            attn_implementation='sdpa', **options,
        ).eval()

    def transcribe(self, samples):
        ranges = list(audio_ranges(samples, self.chunk_seconds))
        if not ranges:
            raise ValueError('No decoded audio samples.')
        records = []
        for begin, end in ranges:
            audio = samples[begin:end]
            text = ''
            if np.any(audio):
                inputs = self.processor.apply_transcription_request(
                    audio=audio, language='zh',
                    processor_kwargs={'return_tensors': 'pt', 'audio_kwargs': {'sampling_rate': 16000}},
                ).to(self.device, self.dtype)
                with torch.inference_mode():
                    generated = self.model.generate(**inputs, max_new_tokens=1024, do_sample=False)
                ids = generated[:, inputs['input_ids'].shape[1]:]
                eos = self.model.generation_config.eos_token_id
                eos = eos if isinstance(eos, list) else [eos]
                if ids.shape[1] >= 1024 and int(ids[0, -1]) not in eos:
                    raise RuntimeError(f'Output token limit at {begin / 16000:.3f}s. Try a shorter --chunk-seconds.')
                if self.qwen:
                    text = self.processor.decode(ids, return_format='transcription_only')[0]
                else:
                    text = self.processor.batch_decode(ids, skip_special_tokens=True)[0]
            records.append({'start': begin / 16000, 'end': end / 16000, 'text': text})
        return records
