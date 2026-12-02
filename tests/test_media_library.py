import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from qwen_transcriber.media_library import (load_audio_metadata, save_download_metadata,
                                          save_transcript, write_media_bundle)


class MediaLibraryTests(TestCase):
    def test_metadata_preserves_chinese_title_duration_and_paths(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            records = [dict(title='标题，第一行\n第二行', duration_seconds=12.25,
                            source_url='https://www.douyin.com/video/123',
                            audio_path=str(directory / '标题.m4a'))]
            save_download_metadata(records, directory)
            data = (directory / 'metadata.csv').read_bytes()
            self.assertTrue(data.startswith(b'\xef\xbb\xbf'))
            table = list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))
            self.assertEqual(table[0]['title'], records[0]['title'])
            self.assertEqual(table[0]['audio_path'], records[0]['audio_path'])
            loaded = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
            self.assertEqual(loaded[0]['duration_seconds'], 12.25)
            self.assertEqual(loaded[0]['transcript_path'], '')

    def test_bundle_pairs_duplicate_titles_with_portable_metadata(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            records = []
            for index, extension in enumerate(('m4a', 'mp3', 'wav')):
                audio = directory / f'会议.{extension}'
                audio.write_bytes(f'audio {index}'.encode())
                record = dict(title='会议', duration_seconds=10 + index,
                              source_url=f'https://www.douyin.com/video/{index}', audio_path=str(audio))
                if index < 2:
                    transcript = directory / f'稿件{index}.txt'
                    transcript.write_text(f'第{index}份中文稿', encoding='utf-8')
                    record['transcript_path'] = str(transcript)
                records.append(record)
            destination = directory / '结果.zip'
            write_media_bundle(destination, records)
            with ZipFile(destination) as bundle:
                metadata = json.loads(bundle.read('metadata.json'))
                self.assertEqual([item['audio_path'] for item in metadata],
                                 ['audio/会议.m4a', 'audio/会议_2.mp3', 'audio/会议_3.wav'])
                self.assertEqual([item['transcript_path'] for item in metadata],
                                 ['transcripts/会议.txt', 'transcripts/会议_2.txt', ''])
                for index, item in enumerate(metadata):
                    self.assertEqual(bundle.read(item['audio_path']), f'audio {index}'.encode())
                    if item['transcript_path']:
                        self.assertEqual(bundle.read(item['transcript_path']).decode('utf-8'), f'第{index}份中文稿')
                self.assertTrue(bundle.read('metadata.csv').startswith(b'\xef\xbb\xbf'))
            self.assertEqual(records[0]['audio_path'], str(directory / '会议.m4a'))

    def test_failed_archive_preserves_existing_destination_and_cleans_temporary_file(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            audio = directory / 'audio.m4a'
            audio.write_bytes(b'audio')
            destination = directory / 'result.zip'
            destination.write_bytes(b'previous archive')
            before = set(directory.iterdir())
            with patch('qwen_transcriber.media_library.ZipFile.write', side_effect=OSError('disk full')):
                with self.assertRaises(OSError):
                    write_media_bundle(destination, [{'audio_path': str(audio)}])
            self.assertEqual(destination.read_bytes(), b'previous archive')
            self.assertEqual(set(directory.iterdir()), before)

    def test_bundle_rejects_overwriting_a_source(self):
        with TemporaryDirectory() as directory:
            audio = Path(directory) / 'audio.m4a'
            audio.write_bytes(b'original')
            with self.assertRaises(ValueError):
                write_media_bundle(audio, [{'audio_path': str(audio)}])
            self.assertEqual(audio.read_bytes(), b'original')

    def test_transcript_updates_sidecar_and_preserves_other_metadata(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            first = dict(title='会议', audio_path=str(directory / '会议.m4a'), duration_seconds=12,
                         source_url='https://www.douyin.com/video/1')
            second = dict(title='其他', audio_path=str(directory / '其他.m4a'), duration_seconds=8,
                          source_url='https://www.douyin.com/video/2')
            save_download_metadata([first, second], directory)
            updated = save_transcript(first, '第一次转写')
            self.assertEqual(updated['transcript_path'], str(directory / '会议.txt'))
            self.assertEqual(load_audio_metadata(directory / '会议.m4a'), updated)
            save_transcript(updated, '第二次转写')
            self.assertEqual((directory / '会议.txt').read_text(encoding='utf-8'), '第二次转写')
            self.assertEqual(load_audio_metadata(directory / '其他.m4a')['title'], '其他')
            self.assertEqual(load_audio_metadata(directory / '其他.m4a')['transcript_path'], '')

    def test_transcript_does_not_overwrite_unrelated_text_or_malformed_manifest(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            record = dict(audio_path=str(directory / '会议.m4a'))
            save_download_metadata([record], directory)
            transcript = directory / '会议.txt'
            transcript.write_text('用户已有笔记', encoding='utf-8')
            with self.assertRaises(FileExistsError):
                save_transcript(record, '新转写')
            self.assertEqual(transcript.read_text(encoding='utf-8'), '用户已有笔记')
            manifest = directory / 'metadata.json'
            manifest.write_text('{', encoding='utf-8')
            self.assertIsNone(load_audio_metadata(directory / '会议.m4a'))
            with self.assertRaises(ValueError):
                save_transcript(record, '新转写')
            self.assertEqual(manifest.read_text(encoding='utf-8'), '{')

    def test_failed_metadata_write_leaves_transcript_retryable(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            record = dict(audio_path=str(directory / '会议.m4a'))
            save_download_metadata([record], directory)
            with patch('qwen_transcriber.media_library.save_download_metadata', side_effect=OSError('disk full')):
                with self.assertRaises(OSError):
                    save_transcript(record, '新转写')
            self.assertFalse((directory / '会议.txt').exists())
            updated = save_transcript(record, '再次转写')
            self.assertEqual(Path(updated['transcript_path']).read_text(encoding='utf-8'), '再次转写')
            with patch('qwen_transcriber.media_library.save_download_metadata', side_effect=OSError('disk full')):
                with self.assertRaises(OSError):
                    save_transcript(updated, '下一次转写')
            self.assertEqual(Path(updated['transcript_path']).read_text(encoding='utf-8'), '再次转写')
