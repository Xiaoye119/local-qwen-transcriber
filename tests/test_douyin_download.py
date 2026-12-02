import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from qwen_transcriber.douyin_download import audio_filename, download_audio, parse_links


URL = 'https://www.douyin.com/video/7709492721560077670'
INFO = {'title': '标题：会议/汇报?', 'statistics': {'aweme_id': '7709492721560077670'},
        'download_link': {'mp3': 'https://douyin.snaptik.fit/audio'}}


class DouyinDownloadTests(TestCase):
    def test_extracts_shared_links_and_deduplicates(self):
        text = ('复制打开抖音 ' + URL + '?share=1\n' + URL + '\n'
                'https://v.douyin.com/b9gNL2M97_Q/ ：作品\n'
                'https://v.douyin.com/b9gNL2M97_Q\nhttps://example.com/video/123')
        self.assertEqual(parse_links(text), [URL, 'https://v.douyin.com/b9gNL2M97_Q/'])

    def test_filename_is_windows_safe_and_title_based(self):
        filename = audio_filename('  会议:/<>|?*\\  内容. ', '123')
        self.assertTrue(filename.startswith('会议'))
        self.assertTrue(filename.endswith('[123]'))
        self.assertFalse(any(character in filename for character in '<>:"/\\|?*'))

    def test_download_preserves_existing_file_and_metadata(self):
        with TemporaryDirectory() as directory:
            destination = Path(directory)
            name = audio_filename(INFO['title'], INFO['statistics']['aweme_id']) + '.mp3'
            existing = destination / name
            existing.write_bytes(b'existing')
            responses = [io.BytesIO(json.dumps(INFO).encode()), io.BytesIO(b'valid audio')]
            with patch('qwen_transcriber.douyin_download.urlopen', side_effect=responses), \
                    patch('qwen_transcriber.douyin_download.audio_details', return_value=(66.15, '.mp3')):
                result = download_audio(URL, destination, Event())
            self.assertEqual(existing.read_bytes(), b'existing')
            self.assertEqual(Path(result['audio_path']).read_bytes(), b'valid audio')
            self.assertEqual(result['title'], INFO['title'])
            self.assertEqual(result['source_url'], URL)
            self.assertEqual(result['duration_seconds'], 66.15)
            self.assertFalse(list(destination.glob('*.part')))

    def test_cancel_during_download_removes_partial_file(self):
        cancel = Event()

        class CancelledAudio(io.BytesIO):
            def read(self, size=-1):
                cancel.set()
                return super().read(size)

        with TemporaryDirectory() as directory:
            responses = [io.BytesIO(json.dumps(INFO).encode()), CancelledAudio(b'audio')]
            with patch('qwen_transcriber.douyin_download.urlopen', side_effect=responses):
                with self.assertRaises(InterruptedError):
                    download_audio(URL, Path(directory), cancel)
            self.assertFalse(list(Path(directory).iterdir()))

    def test_wrong_video_and_missing_audio_are_rejected(self):
        for info in (dict(INFO, statistics={'aweme_id': '123'}), dict(INFO, download_link={})):
            with self.subTest(info=info), TemporaryDirectory() as directory:
                with patch('qwen_transcriber.douyin_download.urlopen', return_value=io.BytesIO(json.dumps(info).encode())):
                    with self.assertRaises(ValueError):
                        download_audio(URL, Path(directory), Event())
                self.assertFalse(list(Path(directory).iterdir()))

    def test_timeout_removes_partial_file(self):
        class TimedOutAudio(io.BytesIO):
            def read(self, size=-1):
                raise TimeoutError('connection stalled')

        with TemporaryDirectory() as directory:
            responses = [io.BytesIO(json.dumps(INFO).encode()), TimedOutAudio()]
            with patch('qwen_transcriber.douyin_download.urlopen', side_effect=responses):
                with self.assertRaises(TimeoutError):
                    download_audio(URL, Path(directory), Event())
            self.assertFalse(list(Path(directory).iterdir()))

    def test_invalid_media_is_never_published(self):
        with TemporaryDirectory() as directory:
            responses = [io.BytesIO(json.dumps(INFO).encode()), io.BytesIO(b'not audio')]
            with patch('qwen_transcriber.douyin_download.urlopen', side_effect=responses), \
                    patch('qwen_transcriber.douyin_download.audio_details', side_effect=ValueError('invalid media')):
                with self.assertRaises(ValueError):
                    download_audio(URL, Path(directory), Event())
            self.assertFalse(list(Path(directory).iterdir()))
