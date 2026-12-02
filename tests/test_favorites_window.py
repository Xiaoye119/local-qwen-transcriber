from queue import SimpleQueue
from threading import Event, Thread, get_ident
from unittest import TestCase
from unittest.mock import Mock, patch

from qwen_transcriber.favorites_window import FavoritesWindow
from qwen_transcriber.douyin_favorites import LoginRequired


class FavoritesWindowTests(TestCase):
    def make_window(self):
        window = FavoritesWindow.__new__(FavoritesWindow)
        window.commands = SimpleQueue()
        window.events = SimpleQueue()
        window.cancel = Event()
        window.running = False
        window.closing = False
        window.closed = False
        window.collections = []
        window.selected_ids = set()
        window.videos = []
        for name in ('window', 'status', 'selection_text', 'preview_text', 'detail', 'progress',
                     'login_button', 'all_button', 'clear_button', 'fetch_button', 'stop_button',
                     'import_button', 'on_import'):
            setattr(window, name, Mock())
        for name in ('folders', 'video_list'):
            widget = Mock()
            widget.get_children.return_value = ()
            setattr(window, name, widget)
        return window

    def test_browser_session_lifecycle_stays_on_one_worker_thread(self):
        window = self.make_window()
        threads = []
        session = Mock()
        session.login.side_effect = lambda *args, **kwargs: threads.append(get_ident()) or []
        session.get_videos.side_effect = lambda *args, **kwargs: threads.append(get_ident()) or []
        session.close.side_effect = lambda: threads.append(get_ident())
        window.commands.put(('login', None))
        window.commands.put(('videos', ['first', 'second']))
        window.commands.put(('close', None))
        with patch('qwen_transcriber.favorites_window.DouyinFavoritesSession', return_value=session) as factory:
            worker = Thread(target=window.run_worker)
            worker.start()
            worker.join(3)
        self.assertFalse(worker.is_alive())
        factory.assert_called_once()
        self.assertEqual(len(set(threads)), 1)
        self.assertNotEqual(threads[0], get_ident())
        session.get_videos.assert_called_once()
        self.assertEqual(session.get_videos.call_args.args[0], ['first', 'second'])
        session.close.assert_called_once()
        self.assertEqual([window.events.get()[0] for _ in range(5)],
                         ['collections', 'done', 'videos', 'done', 'closed'])

    def test_cancel_drops_success_returned_after_stop(self):
        window = self.make_window()
        session = Mock()

        def fetch(*args, **kwargs):
            window.cancel.set()
            return [{'title': 'should not be imported'}]

        session.get_videos.side_effect = fetch
        window.commands.put(('videos', ['first']))
        window.commands.put(('close', None))
        with patch('qwen_transcriber.favorites_window.DouyinFavoritesSession', return_value=session):
            window.run_worker()
        self.assertEqual([window.events.get()[0] for _ in range(3)], ['cancelled', 'done', 'closed'])

    def test_cancellation_also_discards_already_queued_results(self):
        window = self.make_window()
        window.running = True
        window.cancel.set()
        window.events.put(('videos', [{'title': 'stale', 'source_url': 'url'}]))
        window.events.put(('done', None))
        window.poll()
        self.assertEqual(window.videos, [])
        window.video_list.insert.assert_not_called()
        self.assertFalse(window.running)
        window.import_button.configure.assert_called_with(state='disabled')

    def test_expired_login_clears_old_folders_and_requires_login(self):
        window = self.make_window()
        window.collections = [{'id': 'old', 'title': 'old'}]
        window.selected_ids = {'old'}
        session = Mock()
        session.get_videos.side_effect = LoginRequired('请重新登录')
        window.commands.put(('videos', ['old']))
        window.commands.put(('close', None))
        with patch('qwen_transcriber.favorites_window.DouyinFavoritesSession', return_value=session):
            window.run_worker()
        # Leave the close event for a subsequent poll, as in an open window.
        messages = [window.events.get() for _ in range(3)]
        self.assertEqual(messages[0], ('login_required', '请重新登录'))
        window.events.put(messages[0])
        window.events.put(messages[1])
        with patch('qwen_transcriber.favorites_window.messagebox.showerror'):
            window.poll()
        self.assertEqual(window.collections, [])
        self.assertEqual(window.selected_ids, set())
        window.fetch_button.configure.assert_called_with(state='disabled')

    def test_changing_folder_selection_invalidates_old_video_results(self):
        window = self.make_window()
        window.collections = [{'id': 'one', 'title': 'first'}, {'id': 'two', 'title': 'second'}]
        window.videos = [{'video_id': '123', 'title': 'old', 'source_url': 'url'}]
        window.select_all()
        self.assertEqual(window.selected_ids, {'one', 'two'})
        self.assertEqual(window.videos, [])
        window.import_button.configure.assert_called_with(state='disabled')

    def test_import_only_closes_after_parent_accepts_and_waits_for_cleanup(self):
        window = self.make_window()
        window.videos = [{'video_id': '123', 'title': 'a', 'source_url': 'url'}]
        window.on_import.return_value = False
        window.import_links()
        self.assertFalse(window.closing)
        window.on_import.return_value = True
        window.import_links()
        window.on_import.assert_called_with(window.videos)
        self.assertTrue(window.closing)
        self.assertTrue(window.running)
        self.assertEqual(window.commands.get(), ('close', None))
        window.window.destroy.assert_not_called()
        window.events.put(('done', None))
        window.events.put(('closed', None))
        window.poll()
        window.window.destroy.assert_called_once()
        self.assertTrue(window.closed)
        self.assertFalse(window.running)

    def test_close_before_login_does_not_create_a_browser(self):
        window = self.make_window()
        window.close()
        window.close()
        with patch('qwen_transcriber.favorites_window.DouyinFavoritesSession') as factory:
            window.run_worker()
        factory.assert_not_called()
        self.assertEqual(window.events.get(), ('closed', None))
