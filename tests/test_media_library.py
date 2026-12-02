import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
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
            self.assertEqual(loaded[0]['raw_transcript_path'], '')
            self.assertEqual(loaded[0]['report_path'], '')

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
                self.assertTrue(all(item['raw_transcript_path'] == '' and item['report_path'] == ''
                                    for item in metadata))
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


    def test_report_preserves_raw_correction_audit_and_portable_bundle(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            audio = directory / '科研.m4a'
            audio.write_bytes(b'audio')
            record = dict(title='科研', audio_path=str(audio), duration_seconds=5,
                          source_url='https://www.douyin.com/video/1')
            # Existing downloads did not include the new audit paths.
            (directory / 'metadata.json').write_text(json.dumps([record]), encoding='utf-8')
            report = {'model': 'qwen17', 'audio_track': 0, 'duration_seconds': 5,
                      'raw_text': '数据必环', 'chunks': [{'start': 0, 'end': 5, 'text': '数据必环'}],
                      'correction': {'text': '数据闭环',
                                     'edits': [{'start': 2, 'end': 4, 'old': '必环', 'new': '闭环'}],
                                     'rejected': [{'error': 'ambiguous', 'old': '算法', 'new': '算式'}]}}
            updated = save_transcript(record, '数据闭环', report)
            self.assertEqual(Path(updated['transcript_path']).read_text(encoding='utf-8'), '数据闭环')
            self.assertEqual(Path(updated['raw_transcript_path']).name, '科研.raw.txt')
            self.assertEqual(Path(updated['raw_transcript_path']).read_text(encoding='utf-8'), '数据必环')
            self.assertEqual(Path(updated['report_path']).name, '科研.report.json')
            self.assertEqual(json.loads(Path(updated['report_path']).read_text(encoding='utf-8')), report)
            self.assertEqual(load_audio_metadata(audio), updated)
            destination = directory / '结果.zip'
            write_media_bundle(destination, [updated])
            with ZipFile(destination) as bundle:
                metadata = json.loads(bundle.read('metadata.json'))[0]
                self.assertEqual(metadata['raw_transcript_path'], 'raw_transcripts/科研.txt')
                self.assertEqual(metadata['report_path'], 'reports/科研.json')
                self.assertEqual(bundle.read(metadata['raw_transcript_path']).decode('utf-8'), '数据必环')
                self.assertEqual(json.loads(bundle.read(metadata['report_path'])), report)
                self.assertEqual(bundle.read(metadata['transcript_path']).decode('utf-8'), '数据闭环')
                self.assertEqual(bundle.read(metadata['audio_path']), b'audio')
            next_report = dict(report, raw_text='新的原始稿', correction={'text': '新的最终稿',
                                                                   'edits': [], 'rejected': []})
            updated = save_transcript(updated, '新的最终稿', next_report)
            self.assertEqual(Path(updated['raw_transcript_path']).read_text(encoding='utf-8'), '新的原始稿')
            self.assertEqual(json.loads(Path(updated['report_path']).read_text(encoding='utf-8')), next_report)
            self.assertEqual(Path(updated['transcript_path']).read_text(encoding='utf-8'), '新的最终稿')

    def test_audit_sidecars_do_not_overwrite_unrelated_files(self):
        for extension in ('.raw.txt', '.report.json'):
            with self.subTest(extension=extension), TemporaryDirectory() as directory:
                directory = Path(directory)
                record = dict(audio_path=str(directory / '科研.m4a'))
                save_download_metadata([record], directory)
                updated = save_transcript(record, '此前已保存的最终稿')
                unrelated = directory / f'科研{extension}'
                unrelated.write_text('用户已有文件', encoding='utf-8')
                before = {path.name: path.read_bytes() for path in directory.iterdir()}
                with self.assertRaises(FileExistsError):
                    save_transcript(updated, '新最终稿', {'raw_text': '新原始稿'})
                self.assertEqual({path.name: path.read_bytes() for path in directory.iterdir()}, before)

    def test_audit_save_failure_keeps_existing_files_and_is_retryable(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            record = dict(audio_path=str(directory / '科研.m4a'))
            save_download_metadata([record], directory)
            report = {'model': 'qwen17', 'raw_text': '原始稿'}
            for existing in (False, True):
                with self.subTest(existing=existing):
                    if existing:
                        record = save_transcript(record, '已保存最终稿', report)
                    before = {path.name: path.read_bytes() for path in directory.iterdir()}
                    with patch('qwen_transcriber.media_library.save_download_metadata',
                               side_effect=OSError('disk full')):
                        with self.assertRaises(OSError):
                            save_transcript(record, '新最终稿', dict(report, raw_text='新原始稿'))
                    self.assertEqual({path.name: path.read_bytes() for path in directory.iterdir()}, before)
            updated = save_transcript(record, '重试最终稿', dict(report, raw_text='重试原始稿'))
            self.assertEqual(Path(updated['raw_transcript_path']).read_text(encoding='utf-8'), '重试原始稿')

    def test_bundle_cannot_overwrite_audit_source(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            audio = directory / '科研.m4a'
            audio.write_bytes(b'audio')
            record = dict(audio_path=str(audio))
            save_download_metadata([record], directory)
            updated = save_transcript(record, '最终稿', {'raw_text': '原始稿'})
            for field in ('raw_transcript_path', 'report_path'):
                with self.subTest(field=field):
                    source = Path(updated[field])
                    before = source.read_bytes()
                    with self.assertRaises(ValueError):
                        write_media_bundle(source, [updated])
                    self.assertEqual(source.read_bytes(), before)


    def test_partial_publish_failure_rolls_back_and_remains_retryable(self):
        for existing in (False, True):
            for failing_name in ('科研.raw.txt', '科研.report.json', '科研.txt',
                                 'metadata.csv', 'metadata.json'):
                with self.subTest(existing=existing, target=failing_name), TemporaryDirectory() as directory:
                    directory = Path(directory)
                    record = dict(audio_path=str(directory / '科研.m4a'))
                    save_download_metadata([record], directory)
                    if existing:
                        record = save_transcript(record, '旧最终稿',
                                                 {'raw_text': '旧原始稿', 'correction': {'text': '旧最终稿'}})
                    before = {path.name: path.read_bytes() for path in directory.iterdir()}
                    original_replace = Path.replace

                    def fail_one_destination(source, destination):
                        if Path(destination).name == failing_name:
                            raise PermissionError('sharing violation')
                        return original_replace(source, destination)

                    report = {'raw_text': '新原始稿', 'correction': {'text': '新最终稿'}}
                    with patch.object(Path, 'replace', fail_one_destination):
                        with self.assertRaises(PermissionError):
                            save_transcript(record, '新最终稿', report)
                    self.assertEqual({path.name: path.read_bytes() for path in directory.iterdir()}, before)
                    updated = save_transcript(record, '新最终稿', report)
                    self.assertEqual(Path(updated['transcript_path']).read_text(encoding='utf-8'), '新最终稿')
                    self.assertEqual(Path(updated['raw_transcript_path']).read_text(encoding='utf-8'), '新原始稿')
                    self.assertEqual(json.loads(Path(updated['report_path']).read_text(encoding='utf-8')), report)

    def test_failed_desktop_autosave_exports_new_final_without_old_audit(self):
        from qwen_transcriber.desktop import DesktopApp

        with TemporaryDirectory() as directory:
            directory = Path(directory)
            audio = directory / '科研.m4a'
            audio.write_bytes(b'audio')
            record = dict(audio_path=str(audio))
            save_download_metadata([record], directory)
            record = save_transcript(record, '旧最终稿',
                                     {'raw_text': '旧原始稿', 'correction': {'text': '旧最终稿'}})
            item = SimpleNamespace(path=audio, metadata=record)
            # Invoke callbacks without constructing Tk or opening a window.
            app = DesktopApp.__new__(DesktopApp)
            app.files = [item]
            app.tabs, app.file_tab = Mock(), 'files'
            app.tabs.select.return_value = 'dictation'
            app.file_list, app.zip_button = Mock(), Mock()
            app.root, app.status = Mock(), Mock()
            report = {'raw_text': '新原始稿', 'correction': {'text': '新最终稿'}}
            with patch('qwen_transcriber.desktop.save_transcript', side_effect=PermissionError('locked')):
                app.update_file({'index': 0, 'event': 'file_result', 'report': report})
            self.assertNotIn('raw_transcript_path', item.metadata)
            self.assertNotIn('report_path', item.metadata)
            destination = directory / '结果.zip'
            with patch('qwen_transcriber.desktop.filedialog.asksaveasfilename', return_value=str(destination)):
                app.save_zip()
            with ZipFile(destination) as bundle:
                metadata = json.loads(bundle.read('metadata.json'))[0]
                self.assertEqual(bundle.read(metadata['transcript_path']).decode('utf-8'), '新最终稿')
                self.assertEqual(metadata['raw_transcript_path'], '')
                self.assertEqual(metadata['report_path'], '')
                self.assertFalse(any(name.startswith(('raw_transcripts/', 'reports/'))
                                     for name in bundle.namelist()))
            self.assertEqual(Path(record['raw_transcript_path']).read_text(encoding='utf-8'), '旧原始稿')


    def test_locked_unchanged_manifest_does_not_block_rollback(self):
        for existing in (False, True):
            with self.subTest(existing=existing), TemporaryDirectory() as directory:
                directory = Path(directory)
                record = dict(audio_path=str(directory / '科研.m4a'))
                save_download_metadata([record], directory)
                if existing:
                    record = save_transcript(record, '旧最终稿', {'raw_text': '旧原始稿'})
                before = {path.name: path.read_bytes() for path in directory.iterdir()}
                original_replace, original_write = Path.replace, Path.write_bytes

                def locked_replace(source, destination):
                    if Path(destination).name == 'metadata.json':
                        raise PermissionError('sharing violation')
                    return original_replace(source, destination)

                def locked_write(destination, data):
                    if destination.name == 'metadata.json':
                        raise PermissionError('locked file is also not writable')
                    return original_write(destination, data)

                with patch.object(Path, 'replace', locked_replace), patch.object(Path, 'write_bytes', locked_write):
                    with self.assertRaisesRegex(PermissionError, 'sharing violation'):
                        save_transcript(record, '新最终稿', {'raw_text': '新原始稿'})
                self.assertEqual({path.name: path.read_bytes() for path in directory.iterdir()}, before)
                updated = save_transcript(record, '新最终稿', {'raw_text': '新原始稿'})
                self.assertEqual(Path(updated['raw_transcript_path']).read_text(encoding='utf-8'), '新原始稿')
