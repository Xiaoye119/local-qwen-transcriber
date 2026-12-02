import json
from pathlib import Path
from queue import SimpleQueue
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from qwen_transcriber.download_window import DownloadWindow


class DownloadBatchTests(TestCase):
    def test_failed_link_does_not_discard_successful_downloads(self):
        window = DownloadWindow.__new__(DownloadWindow)
        window.cancel = Event()
        window.events = SimpleQueue()
        first = {'title': '一', 'audio_path': 'one.mp3', 'source_url': 'first', 'duration_seconds': 2}
        last = dict(first, title='三', audio_path='three.mp3', source_url='last')
        with TemporaryDirectory() as directory:
            with patch('qwen_transcriber.download_window.download_audio',
                       side_effect=[first, RuntimeError('服务解析失败'), last]):
                window.download_batch(['first', 'broken', 'last'], Path(directory))
            records = json.loads((Path(directory) / 'metadata.json').read_text(encoding='utf-8'))
            self.assertEqual([record['title'] for record in records], ['一', '三'])
        events = []
        while not window.events.empty():
            event, index, value = window.events.get()
            if event != 'started':
                events.append((event, index))
        self.assertEqual(events, [('downloaded', 0), ('failed', 1), ('downloaded', 2), ('done', None)])

    def test_cancelled_batch_skips_remaining_requests(self):
        window = DownloadWindow.__new__(DownloadWindow)
        window.cancel = Event()
        window.events = SimpleQueue()

        def download(*args):
            window.cancel.set()
            raise InterruptedError('停止')

        with TemporaryDirectory() as directory:
            with patch('qwen_transcriber.download_window.download_audio', side_effect=download) as request:
                window.download_batch(['first', 'second'], Path(directory))
            self.assertEqual(request.call_count, 1)
            self.assertFalse((Path(directory) / 'metadata.json').exists())
