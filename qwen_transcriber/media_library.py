"""Persist download metadata and export portable audio/transcript bundles."""
import csv
import io
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile


FIELDS = ('title', 'duration_seconds', 'source_url', 'audio_path', 'transcript_path')


def metadata_contents(records):
    rows = [{field: record.get(field, '') for field in FIELDS} for record in records]
    table = io.StringIO(newline='')
    writer = csv.DictWriter(table, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    return {'metadata.csv': table.getvalue().encode('utf-8-sig'),
            'metadata.json': (json.dumps(rows, ensure_ascii=False, indent=2) + '\n').encode('utf-8')}


def save_download_metadata(records, directory):
    directory = Path(directory)
    contents = metadata_contents(records)
    directory.mkdir(parents=True, exist_ok=True)
    pending = []
    try:
        for name, data in contents.items():
            with NamedTemporaryFile(dir=directory, delete=False) as stream:
                temporary = Path(stream.name)
                pending.append((temporary, directory / name))
                stream.write(data)
        for temporary, destination in pending:
            temporary.replace(destination)
    finally:
        for temporary, destination in pending:
            temporary.unlink(missing_ok=True)


def load_audio_metadata(path):
    path = Path(path).resolve()
    try:
        records = json.loads((path.parent / 'metadata.json').read_text(encoding='utf-8'))
        if not isinstance(records, list):
            return None
        for record in records:
            if (isinstance(record, dict) and isinstance(record.get('audio_path'), str)
                    and Path(record['audio_path']).resolve() == path):
                return record
    except (OSError, ValueError, TypeError):
        pass
    return None


def save_transcript(record, text):
    audio = Path(record['audio_path']).resolve()
    transcript = audio.with_suffix('.txt')
    if transcript == audio:
        raise ValueError('转写稿路径与音频路径相同。')
    records = json.loads((audio.parent / 'metadata.json').read_text(encoding='utf-8'))
    if not isinstance(records, list) or not all(isinstance(item, dict) for item in records):
        raise ValueError('下载元数据格式无效，无法关联转写稿。')
    matches = [item for item in records if isinstance(item.get('audio_path'), str)
               and Path(item['audio_path']).resolve() == audio]
    if len(matches) != 1:
        raise ValueError('下载元数据中没有唯一对应的音频记录。')
    stored = matches[0]
    prior_transcript = stored.get('transcript_path')
    if prior_transcript and not isinstance(prior_transcript, str):
        raise ValueError('下载元数据中的转写稿路径无效。')
    if transcript.exists() and (not prior_transcript or Path(prior_transcript).resolve() != transcript):
        raise FileExistsError(f'同名文本文件已存在，无法覆盖：{transcript}')
    with NamedTemporaryFile(dir=audio.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(text, encoding='utf-8')
        # Register ownership before publishing the TXT so a manifest-write failure
        # cannot leave a new file that is rejected as unrelated on the next retry.
        stored['transcript_path'] = str(transcript)
        save_download_metadata(records, audio.parent)
        temporary.replace(transcript)
    finally:
        temporary.unlink(missing_ok=True)
    return stored


def write_media_bundle(destination, records):
    destination = Path(destination)
    entries = []
    portable = []
    stems = set()
    for record in records:
        audio = Path(record['audio_path'])
        transcript = Path(record['transcript_path']) if record.get('transcript_path') else None
        for source in (audio, transcript):
            if source is None:
                continue
            if not source.is_file():
                raise FileNotFoundError(f'文件已不存在，无法打包：{source}')
            if (source.resolve() == destination.resolve()
                    or (destination.exists() and destination.samefile(source))):
                raise ValueError('压缩包不能覆盖原始音频或转写稿。')
        base = audio.stem or '音频'
        stem = base
        suffix = 2
        while stem.casefold() in stems:
            stem = f'{base}_{suffix}'
            suffix += 1
        stems.add(stem.casefold())
        audio_name = f'audio/{stem}{audio.suffix}'
        transcript_name = f'transcripts/{stem}.txt' if transcript else ''
        entries.append((audio, audio_name))
        if transcript:
            entries.append((transcript, transcript_name))
        portable.append(dict(record, audio_path=audio_name, transcript_path=transcript_name))

    metadata = metadata_contents(portable)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with ZipFile(temporary, 'w', compression=ZIP_DEFLATED) as archive:
            for source, name in entries:
                archive.write(source, name)
            for name, data in metadata.items():
                archive.writestr(name, data)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
