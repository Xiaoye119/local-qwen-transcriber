"""Transcribe local audio; retain partial runs and keep raw ASR separate from review."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import os
import sys
import time
from pathlib import Path

# Keep NVIDIA runtime discovery local to this process and virtual environment.
_dll_handles = []
if os.name == 'nt':
    for relative in ('nvidia/cublas/bin', 'nvidia/cuda_nvrtc/bin'):
        directory = Path(sys.prefix) / 'Lib/site-packages' / relative
        if directory.is_dir():
            os.environ['PATH'] = str(directory) + os.pathsep + os.environ.get('PATH', '')
            _dll_handles.append(os.add_dll_directory(str(directory)))

from faster_whisper import WhisperModel

sys.stdout.reconfigure(encoding='utf-8', errors='backslashreplace')
sys.stderr.reconfigure(encoding='utf-8', errors='backslashreplace')


def timestamp(seconds, srt=False):
    millis = round(seconds * 1000)
    hours, millis = divmod(millis, 3600000)
    minutes, millis = divmod(millis, 60000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02}{',' if srt else '.'}{millis:03}"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def json_safe(value):
    # VAD's unlimited max_speech_duration_s is infinity; keep valid JSON.
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def save_metadata(path, metadata):
    path.write_text(json.dumps(json_safe(metadata), ensure_ascii=False, indent=2,
                               allow_nan=False), encoding='utf-8')


def check_timing(start, end, duration, previous_start, label):
    if not all(math.isfinite(value) for value in (start, end, duration)):
        raise ValueError(f'{label}: non-finite timestamp or duration')
    if not (0 <= start <= end <= duration + 0.1):
        raise ValueError(f'{label}: timestamps {start}, {end} outside duration {duration}')
    if start < previous_start:
        raise ValueError(f'{label}: timestamps are out of order')


def text_gaps(records, duration):
    gaps = []
    cursor = 0.0
    for record in records:
        if not record['text'].strip():
            continue
        start, end = min(record['start'], duration), min(record['end'], duration)
        if start - cursor > 0.05:
            gaps.append({'start': cursor, 'end': start})
        cursor = max(cursor, end)
    if duration - cursor > 0.05:
        gaps.append({'start': cursor, 'end': duration})
    return gaps


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('audio', nargs='+', type=Path)
parser.add_argument('--model', required=True, help='Existing local model directory; no automatic download.')
parser.add_argument('--out', required=True, type=Path)
parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
parser.add_argument('--compute-type', choices=('int8', 'float16', 'int8_float16'), default=None)
parser.add_argument('--hotwords', default=None, help='Optional domain words; recognition hints, not forced replacements.')
parser.add_argument('--no-vad', action='store_true', help='Disable silence filtering for review; does not rerun automatically.')
args = parser.parse_args()

# Check the whole batch before loading a model or touching any output.
stems = [source.stem.casefold() for source in args.audio]
if len(stems) != len(set(stems)):
    parser.error('Input filenames have duplicate stems; use separate output directories.')
for source in args.audio:
    if not source.is_file():
        parser.error(f'Input is not a file: {source}')
    for extension in ('srt', 'txt', 'json'):
        target = args.out / f'{source.stem}.raw.{extension}'
        for candidate in (target, target.with_name(target.name + '.partial')):
            if candidate.exists():
                parser.error(f'Refusing to overwrite existing output: {candidate}')

compute_type = args.compute_type or ('float16' if args.device == 'cuda' else 'int8')
args.out.mkdir(parents=True, exist_ok=True)
model = None
load_seconds = None
for source in args.audio:
    started = time.perf_counter()
    final_paths = {ext: args.out / f'{source.stem}.raw.{ext}' for ext in ('srt', 'txt', 'json')}
    partial_paths = {ext: path.with_name(path.name + '.partial') for ext, path in final_paths.items()}
    metadata = {
        'source': str(source.resolve()), 'source_size_bytes': source.stat().st_size,
        'model': str(Path(args.model).resolve()),
        'library_versions': {name: version(name) for name in ('faster-whisper', 'ctranslate2')},
        'device': args.device, 'compute_type': compute_type, 'hotwords': args.hotwords,
        'vad_filter': not args.no_vad, 'started_at': utc_now(), 'finished_at': None,
        'run_status': 'running', 'review_status': 'not_manually_verified',
        'status': 'machine transcription, not manually verified',
        'iterator_exhausted': False, 'segments': [], 'error': None,
        'checks': {'timestamp_bounds_passed': None, 'timestamps_ordered': None},
    }
    # Exclusive creation also prevents two processes from sharing this run.
    with partial_paths['json'].open('x', encoding='utf-8') as manifest:
        manifest.write(json.dumps(metadata, ensure_ascii=False, indent=2))
    promoted = []
    try:
        with source.open('rb') as audio_file:
            metadata['source_sha256'] = hashlib.file_digest(audio_file, 'sha256').hexdigest()
        if model is None:
            load_start = time.perf_counter()
            model = WhisperModel(args.model, device=args.device, compute_type=compute_type,
                                 cpu_threads=8, local_files_only=True)
            load_seconds = round(time.perf_counter() - load_start, 3)
            print(f'MODEL LOADED: {args.device}/{compute_type} in {load_seconds}s', flush=True)
        metadata['model_load_seconds'] = load_seconds
        decode_start = time.perf_counter()
        segments, info = model.transcribe(
            str(source), language='zh', beam_size=5, vad_filter=not args.no_vad,
            word_timestamps=True, condition_on_previous_text=False,
            hotwords=args.hotwords,
            initial_prompt='\u4ee5\u4e0b\u662f\u666e\u901a\u8bdd\u89c6\u9891\uff0c\u4f7f\u7528\u7b80\u4f53\u4e2d\u6587\u8f6c\u5199\u3002',
        )
        if not math.isfinite(info.duration) or info.duration < 0:
            raise ValueError(f'Invalid decoded audio duration: {info.duration}')
        metadata.update({
            'language': info.language, 'duration': info.duration,
            'duration_after_vad': info.duration_after_vad,
            'transcription_options': asdict(info.transcription_options),
            'vad_options': asdict(info.vad_options) if info.vad_options else None,
        })
        save_metadata(partial_paths['json'], metadata)
        previous_segment_start = previous_word_start = -1.0
        with partial_paths['srt'].open('x', encoding='utf-8') as srt, \
             partial_paths['txt'].open('x', encoding='utf-8') as text:
            text.write('\u673a\u5668\u9010\u5b57\u8f6c\u5199\u8349\u7a3f\uff1b\u672a\u9010\u53e5\u4eba\u5de5\u6821\u5bf9\uff1b\u672a\u4f5c\u6458\u8981\u6216\u5185\u5bb9\u8865\u5199\u3002\n\n')
            for index, segment in enumerate(segments, 1):
                check_timing(segment.start, segment.end, info.duration,
                             previous_segment_start, f'segment {segment.id}')
                previous_segment_start = segment.start
                for word in segment.words or []:
                    check_timing(word.start, word.end, info.duration,
                                 previous_word_start, f'word in segment {segment.id}')
                    previous_word_start = word.start
                metadata['segments'].append({
                    'id': segment.id, 'start': segment.start, 'end': segment.end,
                    'text': segment.text, 'avg_logprob': segment.avg_logprob,
                    'no_speech_prob': segment.no_speech_prob,
                    'words': [
                        {'start': w.start, 'end': w.end, 'word': w.word, 'probability': w.probability}
                        for w in (segment.words or [])
                    ],
                })
                line = segment.text.strip()
                srt.write(f'{index}\n{timestamp(segment.start, True)} --> {timestamp(segment.end, True)}\n{line}\n\n')
                text.write(f'[{timestamp(segment.start)} \u2013 {timestamp(segment.end)}] {line}\n')
                srt.flush()
                text.flush()
                print(f'{source.stem} {timestamp(segment.end)} {line}', flush=True)
        metadata.update({
            'iterator_exhausted': True, 'run_status': 'processing_complete',
            'elapsed_seconds': round(time.perf_counter() - decode_start, 2),
            'finished_at': utc_now(),
            'checks': {
                'timestamp_bounds_passed': True, 'timestamps_ordered': True,
                'segment_count': len(metadata['segments']),
                'untranscribed_intervals': text_gaps(metadata['segments'], info.duration),
                'interval_note': 'No emitted text; may be silence or missed speech. Review audio; these checks do not prove content completeness.',
            },
        })
        save_metadata(partial_paths['json'], metadata)
        # JSON is the commit marker; incomplete runs retain .partial files.
        for ext in ('srt', 'txt', 'json'):
            partial_paths[ext].rename(final_paths[ext])
            promoted.append(ext)
        print(f"PROCESSING COMPLETE {source.stem}: {len(metadata['segments'])} segments; manual review pending", flush=True)
    except BaseException as error:
        for ext in reversed(promoted):
            final_paths[ext].rename(partial_paths[ext])
        metadata.update({
            'run_status': 'failed', 'finished_at': utc_now(),
            'elapsed_seconds': round(time.perf_counter() - started, 2),
            'error': {'type': type(error).__name__, 'message': str(error)},
        })
        save_metadata(partial_paths['json'], metadata)
        print(f"FAILED {source.stem}; inspect {partial_paths['json']}", file=sys.stderr, flush=True)
        raise
