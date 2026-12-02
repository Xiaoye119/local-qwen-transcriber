"""Persist download metadata and export portable audio/transcript bundles."""
import csv
import io
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile


FIELDS = ('title', 'duration_seconds', 'source_url', 'audio_path', 'transcript_path',
          'raw_transcript_path', 'report_path')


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


def save_transcript(record, text, report=None):
    audio = Path(record['audio_path']).resolve()
    outputs = {}
    if report is not None:
        outputs['raw_transcript_path'] = (audio.with_suffix('.raw.txt'), report['raw_text'])
        outputs['report_path'] = (audio.with_suffix('.report.json'),
                                  json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    outputs['transcript_path'] = (audio.with_suffix('.txt'), text)
    if any(destination == audio for destination, _ in outputs.values()):
        raise ValueError('转写稿路径与音频路径相同。')
    records = json.loads((audio.parent / 'metadata.json').read_text(encoding='utf-8'))
    if not isinstance(records, list) or not all(isinstance(item, dict) for item in records):
        raise ValueError('下载元数据格式无效，无法关联转写稿。')
    matches = [item for item in records if isinstance(item.get('audio_path'), str)
               and Path(item['audio_path']).resolve() == audio]
    if len(matches) != 1:
        raise ValueError('下载元数据中没有唯一对应的音频记录。')
    stored = matches[0]
    for field, (destination, _) in outputs.items():
        prior = stored.get(field)
        if prior and not isinstance(prior, str):
            raise ValueError('下载元数据中的转写稿路径无效。')
        if destination.exists() and (not prior or Path(prior).resolve() != destination):
            raise FileExistsError(f'同名文件已存在，无法覆盖：{destination}')
    manifests = [audio.parent / 'metadata.csv', audio.parent / 'metadata.json']
    destinations = [destination for destination, _ in outputs.values()] + manifests
    previous = {destination: destination.read_bytes() if destination.exists() else None
                for destination in destinations}
    pending = []
    published = []
    try:
        for field, (destination, contents) in outputs.items():
            with NamedTemporaryFile(dir=audio.parent, delete=False) as stream:
                temporary = Path(stream.name)
                pending.append((temporary, destination))
                stream.write(contents.encode('utf-8'))
            stored[field] = str(destination)
        for temporary, destination in pending:
            temporary.replace(destination)
            published.append(destination)
        # Publish the manifest last; restore the prior generation if any write fails.
        published.extend(manifests)
        save_download_metadata(records, audio.parent)
    except Exception:
        for destination in reversed(published):
            current = destination.read_bytes() if destination.exists() else None
            if current == previous[destination]:
                continue
            if previous[destination] is None:
                destination.unlink(missing_ok=True)
            else:
                destination.write_bytes(previous[destination])
        raise
    finally:
        for temporary, destination in pending:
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
        raw = Path(record['raw_transcript_path']) if record.get('raw_transcript_path') else None
        report = Path(record['report_path']) if record.get('report_path') else None
        for source in (audio, transcript, raw, report):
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
        raw_name = f'raw_transcripts/{stem}.txt' if raw else ''
        report_name = f'reports/{stem}.json' if report else ''
        entries.append((audio, audio_name))
        if transcript:
            entries.append((transcript, transcript_name))
        if raw:
            entries.append((raw, raw_name))
        if report:
            entries.append((report, report_name))
        portable.append(dict(record, audio_path=audio_name, transcript_path=transcript_name,
                             raw_transcript_path=raw_name, report_path=report_name))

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
