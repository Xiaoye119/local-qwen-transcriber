"""Save one UTF-8 transcript per completed input."""
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile


def write_transcript_zip(destination, transcripts):
    names = set()
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with ZipFile(temporary, 'w', compression=ZIP_DEFLATED) as archive:
            for source, text in transcripts:
                stem = source.stem or '转写稿'
                name = f'{stem}.txt'
                suffix = 2
                while name.casefold() in names:
                    name = f'{stem}_{suffix}.txt'
                    suffix += 1
                names.add(name.casefold())
                archive.writestr(name, text.encode('utf-8'))
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
