import json
from pathlib import Path
from queue import SimpleQueue
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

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


class FavoritesImportTests(TestCase):
    def window(self, text=''):
        window = DownloadWindow.__new__(DownloadWindow)
        window.running = False
        window.closing = False
        window.links = Mock()
        window.links.get.return_value = text
        window.status = Mock()
        return window

    def test_import_merges_existing_pasted_links_and_deduplicates(self):
        first = 'https://www.douyin.com/video/7709492721560077670'
        second = 'https://www.douyin.com/video/7712089591775662050'
        window = self.window('分享 ' + first + '?foo=1')
        result = window.import_favorites([{'source_url': first}, {'source_url': second}, {'source_url': second}])
        self.assertTrue(result)
        window.links.insert.assert_called_once_with('1.0', first + '\n' + second)
        self.assertIn('1 条新链接', window.status.set.call_args.args[0])

    def test_import_never_changes_active_download_input(self):
        window = self.window()
        window.running = True
        self.assertFalse(window.import_favorites([{'source_url': 'https://www.douyin.com/video/123'}]))
        window.links.delete.assert_not_called()

    def test_close_waits_for_favorites_browser_cleanup(self):
        window = self.window()
        window.window = Mock()
        window.favorites_window = Mock()
        window.favorites_window.window.winfo_exists.return_value = True
        window.close()
        window.favorites_window.close.assert_called_once()
        window.window.destroy.assert_not_called()
        window.window.after.assert_called_once_with(100, window.close)
        window.favorites_window.window.winfo_exists.return_value = False
        window.close()
        window.window.destroy.assert_called_once()

    def test_close_cancels_download_before_waiting_for_browser(self):
        window = self.window()
        window.running = True
        window.cancel = Event()
        window.window = Mock()
        window.favorites_window = Mock()
        window.favorites_window.window.winfo_exists.return_value = True
        window.close()
        self.assertTrue(window.cancel.is_set())
        window.window.destroy.assert_not_called()
