import json
from threading import Event
from unittest import TestCase
from unittest.mock import Mock

from qwen_transcriber.douyin_favorites import (
    DouyinFavoritesSession, FavoritesError, LoginRequired, FOLDERS_API,
    VIDEOS_API, PROFILE_API, _page_data,
)


def page(key, rows, cursor=0, more=False):
    return {'status_code': 0, key: rows, 'cursor': cursor, 'has_more': int(more)}


class DouyinFavoritesTests(TestCase):
    def session(self, responses):
        session = DouyinFavoritesSession()
        session._prepare_folders = Mock()
        session._verify_login = Mock()
        session._fetch = Mock(side_effect=responses)
        session._page = Mock()
        session._click_text = Mock(return_value=True)
        session._folders = {'11': {'id': '11', 'title': 'AI', 'item_count': 2},
                            '22': {'id': '22', 'title': 'Work', 'item_count': 1}}
        return session

    def test_all_folder_pages_are_read_and_deduplicated(self):
        folder = {'collects_id_str': '7709492721560077670', 'collects_name': '汇报', 'total_number': 52}
        session = self.session([
            page('collects_list', [folder], cursor=20, more=True),
            page('collects_list', [folder, {'collects_id': 22, 'collects_name': 'AI', 'total_number': 0}]),
        ])
        result = session.list_collections(Event())
        self.assertEqual([item['id'] for item in result], ['7709492721560077670', '22'])
        self.assertEqual(result[0]['item_count'], 52)
        self.assertEqual(session._fetch.call_args_list[1].args[:3], (FOLDERS_API, '20', None))

    def test_all_video_pages_and_multiple_folders_share_one_video(self):
        video1 = {'aweme_id': '101', 'desc': '第一条'}
        video2 = {'aweme_id': '102', 'desc': '第二条'}
        session = self.session([
            page('aweme_list', [video1], cursor=10, more=True),
            page('aweme_list', [video1, video2]),
            page('aweme_list', [video2, {'aweme_id': '103', 'desc': '第三条'}]),
        ])
        result = session.get_videos(['11', '22', '11'], Event())
        self.assertEqual([item['video_id'] for item in result], ['101', '102', '103'])
        self.assertEqual(result[1]['collection_ids'], ['11', '22'])
        self.assertEqual(result[2]['source_url'], 'https://www.douyin.com/video/103')
        self.assertEqual(session._fetch.call_args_list[1].args[:3], (VIDEOS_API, '10', '11'))
        self.assertEqual(session._fetch.call_args_list[2].args[:3], (VIDEOS_API, '0', '22'))

    def test_empty_folder_is_valid_only_with_explicit_success_and_end(self):
        session = self.session([page('collects_list', [])])
        self.assertEqual(session.list_collections(Event()), [])
        for response in ({}, {'status_code': 0, 'has_more': 0},
                         {'status_code': 0, 'collects_list': [], 'has_more': '0'},
                         {'status_code': 0, 'collects_list': []}):
            with self.subTest(response=response), self.assertRaises(FavoritesError):
                _page_data(response, 'collects_list')

    def test_repeated_cursor_never_reports_partial_success(self):
        session = self.session([
            page('collects_list', [{'collects_id': '11'}], cursor=1, more=True),
            page('collects_list', [{'collects_id': '22'}], cursor=1, more=True),
        ])
        with self.assertRaisesRegex(FavoritesError, '同一页'):
            session.list_collections(Event())

    def test_expired_login_on_later_page_discards_entire_result(self):
        session = self.session([
            page('aweme_list', [{'aweme_id': '101'}], cursor=10, more=True),
            {'status_code': 20003},
        ])
        with self.assertRaises(LoginRequired):
            session.get_videos(['11'], Event())

    def test_missing_cursor_or_invalid_row_does_not_silently_truncate(self):
        for payload in (
            {'status_code': 0, 'aweme_list': [], 'has_more': 1},
            page('aweme_list', [None]),
            page('aweme_list', [{'aweme_id': 'not-a-video'}]),
        ):
            with self.subTest(payload=payload), self.assertRaises(FavoritesError):
                self.session([payload]).get_videos(['11'], Event())

    def test_cancel_between_pages_stops_before_next_request(self):
        cancel = Event()
        session = self.session([page('aweme_list', [{'aweme_id': '101'}], cursor=10, more=True)])
        with self.assertRaises(InterruptedError):
            session.get_videos(['11'], cancel, lambda status: cancel.set())
        self.assertEqual(session._fetch.call_count, 1)

    def test_cancellation_on_final_page_does_not_publish_folders_or_videos(self):
        for operation, payload in (
            ('folders', page('collects_list', [{'collects_id': '33'}])),
            ('videos', page('aweme_list', [{'aweme_id': '101'}])),
        ):
            session = self.session([payload])
            cancel = Event()
            with self.subTest(operation=operation), self.assertRaises(InterruptedError):
                if operation == 'folders':
                    session.list_collections(cancel, lambda status: cancel.set())
                else:
                    session.get_videos(['11'], cancel, lambda status: cancel.set())
            self.assertNotIn('33', session._folders)

    def test_image_posts_are_counted_and_not_sent_to_audio_downloader(self):
        session = self.session([page('aweme_list', [
            {'aweme_id': '101', 'aweme_type': 68, 'images': [{'url': 'image'}]},
            {'aweme_id': '102', 'desc': 'spoken video'},
        ])])
        messages = []
        result = session.get_videos(['11'], Event(), messages.append)
        self.assertEqual([item['video_id'] for item in result], ['102'])
        self.assertIn('跳过 1 条图文', messages[-1])

    def test_unknown_folder_and_empty_selection_do_not_fetch(self):
        session = self.session([])
        self.assertEqual(session.get_videos([], Event()), [])
        with self.assertRaises(FavoritesError):
            session.get_videos(['999'], Event())
        session._fetch.assert_not_called()

    def test_stale_cookies_alone_do_not_prove_login(self):
        session = DouyinFavoritesSession()
        session._fetch = Mock(return_value={'status_code': 0, 'user': {'uid': '0'}})
        with self.assertRaises(LoginRequired):
            session._verify_login(Event())
        session._fetch.return_value = {'status_code': 0, 'user': {'uid': '123'}}
        session._verify_login(Event())

    def test_native_signed_response_is_used_only_for_exact_folder_and_page(self):
        session = DouyinFavoritesSession()
        session._has_session = Mock(return_value=True)
        session._page = Mock()
        wanted = page('aweme_list', [{'aweme_id': '101'}])
        session._observed[(VIDEOS_API, '10', '11')] = wanted
        session._observed[(VIDEOS_API, '10', '22')] = page('aweme_list', [{'aweme_id': '999'}])
        self.assertEqual(session._fetch(VIDEOS_API, '10', '11', Event()), wanted)
        session._page.evaluate.assert_not_called()

    def test_unsigned_fetch_failure_falls_back_to_native_page_requests(self):
        session = DouyinFavoritesSession()
        session._has_session = Mock(return_value=True)
        session._page = Mock()
        session._page.evaluate.return_value = {'http_status': 403}
        expected = page('collects_list', [])
        session._wait_observed = Mock(return_value=expected)
        self.assertEqual(session._fetch(FOLDERS_API, '0', None, Event()), expected)
        session._wait_observed.assert_called_once()

    def test_failed_browser_response_cannot_poison_good_native_cache(self):
        session = DouyinFavoritesSession()
        response = Mock()
        response.url = 'https://www.douyin.com' + FOLDERS_API + '?cursor=0'
        response.status = 200
        good = page('collects_list', [{'collects_id': '11'}])
        response.json.return_value = good
        session._observe_response(response)
        for invalid in ({'status_code': 20003}, {'status_code': 0}, 'verification-page'):
            response.json.return_value = invalid
            session._observe_response(response)
            self.assertEqual(session._observed[(FOLDERS_API, '0', None)], good)

    def test_qr_redirect_context_loss_is_retried(self):
        session = DouyinFavoritesSession()
        session._has_session = Mock(return_value=True)
        session._page = Mock()
        session._page.is_closed.return_value = False
        expected = {'status_code': 0, 'user': {'uid': '123'}}
        session._page.evaluate.side_effect = [
            RuntimeError('Execution context was destroyed, most likely because of a navigation'),
            {'http_status': 200, 'body': json.dumps(expected)},
        ]
        self.assertEqual(session._fetch(PROFILE_API, 0, None, Event()), expected)
        self.assertEqual(session._page.evaluate.call_count, 2)

    def test_qr_redirect_retry_does_not_swallow_cancellation(self):
        session = DouyinFavoritesSession()
        session._has_session = Mock(return_value=True)
        session._page = Mock()
        session._page.is_closed.return_value = False
        session._page.evaluate.side_effect = RuntimeError('Execution context was destroyed')
        cancel = Event()
        session._page.wait_for_timeout.side_effect = lambda delay: cancel.set()
        with self.assertRaises(InterruptedError):
            session._fetch(PROFILE_API, 0, None, cancel)
        self.assertEqual(session._page.evaluate.call_count, 1)

    def test_cancel_after_browser_response_never_returns_success(self):
        session = DouyinFavoritesSession()
        session._has_session = Mock(return_value=True)
        session._page = Mock()
        cancel = Event()

        def respond(*args):
            cancel.set()
            return {'http_status': 200, 'body': json.dumps(page('collects_list', []))}

        session._page.evaluate.side_effect = respond
        with self.assertRaises(InterruptedError):
            session._fetch(FOLDERS_API, '0', None, cancel)

    def test_close_releases_playwright_even_if_browser_close_fails(self):
        session = DouyinFavoritesSession()
        session._context = Mock()
        session._context.close.side_effect = RuntimeError('closed externally')
        playwright = session._playwright = Mock()
        with self.assertRaises(RuntimeError):
            session.close()
        playwright.stop.assert_called_once()
        self.assertIsNone(session._page)
        self.assertIsNone(session._context)

    def test_numeric_folder_ids_keep_all_digits_from_browser_response_text(self):
        session = DouyinFavoritesSession()
        session._has_session = Mock(return_value=True)
        session._page = Mock()
        exact_id = 7709492721560077670
        session._page.evaluate.return_value = {'http_status': 200, 'body': json.dumps(
            page('collects_list', [{'collects_id': exact_id}]))}
        payload = session._fetch(FOLDERS_API, 0, None, Event())
        self.assertEqual(payload['collects_list'][0]['collects_id'], exact_id)


if __name__ == '__main__':
    import unittest
    unittest.main()
