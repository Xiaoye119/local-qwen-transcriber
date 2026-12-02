"""Read the signed-in user's Douyin folders through their local browser.

The browser owns its login state; credentials never enter download metadata.
All session methods must run on the same worker thread as Playwright.
"""
import json
import os
from pathlib import Path
import re
from time import monotonic
from urllib.parse import parse_qs, urlsplit


HOME = 'https://www.douyin.com'
FAVORITES_PAGE = HOME + '/user/self?showTab=favorite_collection'
FOLDERS_API = '/aweme/v1/web/collects/list/'
VIDEOS_API = '/aweme/v1/web/collects/video/list/'
PROFILE_API = '/aweme/v1/web/user/profile/self/'
IDENTIFIER = re.compile(r'^[0-9]{1,30}$')
SESSION_COOKIES = {'sessionid', 'sessionid_ss', 'sid_guard'}

# Run in the real Douyin page so its request hooks and cookies remain in the
# browser. Only read endpoints are accepted by the Python caller.
FETCH_PAGE = r'''async ({endpoint, cursor, collectionId}) => {
    const params = new URLSearchParams({
        device_platform: 'webapp', aid: '6383', channel: 'channel_pc_web',
        cookie_enabled: String(navigator.cookieEnabled),
        browser_language: navigator.language, browser_platform: navigator.platform,
        browser_name: 'Chrome', version_code: '170400', version_name: '17.4.0',
        cursor: String(cursor), count: '20'
    });
    if (collectionId) params.set('collects_id', collectionId);
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 15000);
    try {
        const response = await fetch(endpoint + '?' + params.toString(), {
            credentials: 'include', signal: controller.signal
        });
        if (!response.ok) return {http_status: response.status};
        return {http_status: response.status, body: await response.text()};
    } catch (_) { return {network_error: true}; }
    finally { clearTimeout(timer); }
}'''


class FavoritesError(RuntimeError):
    pass


class LoginRequired(FavoritesError):
    pass


def _check_cancel(cancel):
    if cancel.is_set():
        raise InterruptedError('已停止读取抖音收藏夹。')


def _identifier(value):
    text = str(value or '')
    if not IDENTIFIER.fullmatch(text):
        raise FavoritesError('抖音返回了无法识别的条目编号，请刷新后重试。')
    return text


def _page_data(payload, key):
    """Validate pagination before allowing an empty or complete result."""
    if not isinstance(payload, dict) or payload.get('status_code') != 0:
        status = payload.get('status_code') if isinstance(payload, dict) else None
        if status in (8, 9, 20001, 20003):
            raise LoginRequired('抖音登录已失效，请重新扫码登录。')
        raise FavoritesError('抖音没有返回有效的收藏数据，请在浏览器检查登录或验证提示后重试。')
    if payload.get('has_more') not in (True, False, 0, 1) or 'has_more' not in payload:
        raise FavoritesError('抖音分页信息发生变化，未将当前结果当作完整列表。')
    more = bool(payload['has_more'])
    if key not in payload or not isinstance(payload[key], list):
        if payload.get(key) is None and key in payload and not more:
            rows = []
        else:
            raise FavoritesError('抖音返回的数据格式发生变化，请稍后重试。')
    else:
        rows = payload[key]
    cursor = payload.get('cursor')
    if more and (isinstance(cursor, bool) or not isinstance(cursor, (int, str)) or not str(cursor).isdigit()):
        raise FavoritesError('抖音未返回下一页位置，未将当前结果当作完整列表。')
    return rows, str(cursor) if more else None


class DouyinFavoritesSession:
    def __init__(self, profile_dir=None):
        base = Path(os.environ.get('LOCALAPPDATA', Path.home() / 'AppData' / 'Local'))
        self.profile_dir = Path(profile_dir) if profile_dir else base / 'LocalQwenTranscriber' / 'douyin-browser'
        self._playwright = None
        self._context = None
        self._page = None
        self._observed = {}
        self._folders = {}

    def _open(self):
        if self._page is not None and not self._page.is_closed():
            return
        self.close()
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as error:
            raise FavoritesError('缺少浏览器组件，请重新运行桌面版安装脚本安装 Playwright。') from error
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        self._playwright = sync_playwright().start()
        for channel in ('msedge', 'chrome', None):
            options = {'channel': channel} if channel else {}
            try:
                self._context = self._playwright.chromium.launch_persistent_context(
                    str(self.profile_dir), headless=False, chromium_sandbox=True, locale='zh-CN',
                    viewport={'width': 1120, 'height': 800}, **options)
                break
            except Exception:
                continue
        if self._context is None:
            self.close()
            raise FavoritesError('无法打开登录浏览器。请安装 Edge 或 Chrome，并关闭此前打开的抖音登录窗口后重试。')
        self._page = self._context.pages[0] if self._context.pages else self._context.new_page()
        self._page.set_default_timeout(5000)
        self._context.on('response', self._observe_response)

    def _observe_response(self, response):
        parts = urlsplit(response.url)
        if parts.hostname not in ('www.douyin.com', 'www-hj.douyin.com') or parts.path not in (FOLDERS_API, VIDEOS_API, PROFILE_API):
            return
        query = parse_qs(parts.query)
        key = (parts.path, query.get('cursor', ['0'])[0], query.get('collects_id', [None])[0])
        try:
            if response.status == 200:
                payload = response.json()
                if not isinstance(payload, dict) or payload.get('status_code') != 0:
                    return
                if parts.path == PROFILE_API:
                    user = payload.get('user')
                    if not isinstance(user, dict) or str(user.get('uid') or '') in ('', '0'):
                        return
                else:
                    _page_data(payload, 'collects_list' if parts.path == FOLDERS_API else 'aweme_list')
                self._observed[key] = payload
        except Exception:
            pass

    def _click_text(self, text):
        for locator in self._page.get_by_text(text, exact=True).all():
            if locator.is_visible():
                locator.click(timeout=5000)
                return True
        return False

    def _prepare_folders(self, cancel):
        self._observed.clear()
        self._navigate()
        deadline = monotonic() + 15
        while monotonic() < deadline:
            _check_cancel(cancel)
            if any(key[0] == FOLDERS_API for key in self._observed):
                return
            self._click_text('收藏')
            self._page.wait_for_timeout(500)
            self._click_text('收藏夹')
            self._page.wait_for_timeout(500)
        # The direct request below may still work when the site's layout changes.

    def _wait_observed(self, endpoint, cursor, collection_id, cancel):
        key = (endpoint, str(cursor), collection_id)
        deadline = monotonic() + 15
        while monotonic() < deadline:
            _check_cancel(cancel)
            if key in self._observed:
                return self._observed[key]
            if endpoint != PROFILE_API:
                self._page.mouse.move(850, 600)
                self._page.mouse.wheel(0, 1200)
            self._page.wait_for_timeout(500)
        raise FavoritesError('抖音页面没有加载完整数据，请检查浏览器的登录或验证提示后重试；当前结果不会导入。')

    def _navigate(self):
        try:
            self._page.goto(FAVORITES_PAGE, wait_until='domcontentloaded', timeout=30000)
        except Exception as error:
            raise FavoritesError('未能打开抖音收藏页面，请检查网络并重试。') from error

    def _has_session(self):
        if self._context is None or self._page is None or self._page.is_closed():
            return False
        try:
            return any(cookie.get('name') in SESSION_COOKIES and cookie.get('value')
                       for cookie in self._context.cookies(HOME))
        except Exception:
            return False

    def _fetch(self, endpoint, cursor, collection_id, cancel):
        _check_cancel(cancel)
        if endpoint not in (FOLDERS_API, VIDEOS_API, PROFILE_API):
            raise ValueError('Unsupported Douyin endpoint')
        if not self._has_session():
            raise LoginRequired('请先扫码登录抖音；登录窗口关闭后请重新连接。')
        key = (endpoint, str(cursor), collection_id)
        if key in self._observed:
            return self._observed[key]
        for attempt in range(3):
            try:
                result = self._page.evaluate(FETCH_PAGE, {
                    'endpoint': endpoint, 'cursor': cursor, 'collectionId': collection_id})
                break
            except Exception as error:
                _check_cancel(cancel)
                # Scanning the QR triggers a navigation; its old JS context may
                # disappear between the cookie check and the first API read.
                navigating = any(text in str(error).lower() for text in (
                    'execution context was destroyed', 'cannot find context', 'because of a navigation'))
                if not navigating or attempt == 2 or self._page.is_closed():
                    raise FavoritesError('读取中断，请保持抖音浏览器窗口打开后重试。') from error
                self._page.wait_for_timeout(500)
                _check_cancel(cancel)
                if key in self._observed:
                    return self._observed[key]
        _check_cancel(cancel)
        try:
            # Folder IDs can be numeric and larger than JavaScript's safe integer
            # range. Parse the raw response in Python to preserve every digit.
            data = json.loads(result.get('body', '')) if isinstance(result, dict) else None
        except (json.JSONDecodeError, TypeError):
            data = None
        if isinstance(data, dict) and data.get('status_code') == 0:
            return data
        if isinstance(data, dict) and data.get('status_code') in (8, 9, 20001, 20003):
            raise LoginRequired('抖音登录已失效，请重新扫码登录。')
        # Some site versions do not sign direct fetches. In that case consume
        # the official page's own signed requests, including its pagination.
        return self._wait_observed(endpoint, cursor, collection_id, cancel)

    def _verify_login(self, cancel):
        payload = self._fetch(PROFILE_API, 0, None, cancel)
        user = payload.get('user') if isinstance(payload, dict) else None
        if not isinstance(user, dict) or str(user.get('uid') or '') in ('', '0') or payload.get('status_code') != 0:
            raise LoginRequired('抖音尚未完成登录或登录已失效，请重新扫码。')

    def _pages(self, endpoint, key, collection_id, cancel):
        cursor = '0'
        visited = set()
        while True:
            _check_cancel(cancel)
            rows, next_cursor = _page_data(self._fetch(endpoint, cursor, collection_id, cancel), key)
            yield rows
            if next_cursor is None:
                return
            visited.add(cursor)
            if next_cursor in visited:
                raise FavoritesError('抖音重复返回同一页，已停止；当前结果不会作为完整列表导入。')
            cursor = next_cursor
            if cancel.wait(0.4):
                _check_cancel(cancel)

    def login(self, cancel, on_status=lambda text: None, timeout_seconds=300):
        _check_cancel(cancel)
        on_status('正在打开抖音登录页面…')
        self._open()
        self._navigate()
        on_status('请在打开的抖音官方页面扫码登录；完成后会自动读取收藏夹。')
        deadline = monotonic() + timeout_seconds
        last_error = None
        while monotonic() < deadline:
            _check_cancel(cancel)
            if self._page.is_closed():
                raise FavoritesError('登录浏览器已关闭，请重新扫码登录。')
            if self._has_session():
                try:
                    self._verify_login(cancel)
                    return self.list_collections(cancel, on_status)
                except LoginRequired as error:
                    last_error = error
            # Playwright must pump its event loop while waiting for QR login.
            self._page.wait_for_timeout(500)
        raise LoginRequired('等待扫码登录超时，请点击扫码登录重试。') from last_error

    def list_collections(self, cancel, on_status=lambda text: None):
        self._prepare_folders(cancel)
        self._verify_login(cancel)
        folders = {}
        for rows in self._pages(FOLDERS_API, 'collects_list', None, cancel):
            for row in rows:
                if not isinstance(row, dict):
                    raise FavoritesError('抖音返回了无法识别的收藏夹，未将结果当作完整列表。')
                folder_id = _identifier(row.get('collects_id_str') or row.get('collects_id') or row.get('collection_folder_id'))
                title = str(row.get('collects_name') or row.get('collection_folder_name') or '未命名收藏夹').strip()
                count = row.get('total_number', row.get('video_total', row.get('item_count', 0)))
                try:
                    count = max(0, int(count or 0))
                except (TypeError, ValueError):
                    count = 0
                folders[folder_id] = {'id': folder_id, 'title': title, 'item_count': count}
            on_status(f'已读取 {len(folders)} 个收藏夹…')
        on_status(f'收藏夹读取完成，共 {len(folders)} 个。')
        _check_cancel(cancel)
        self._folders = folders
        return list(folders.values())

    def get_videos(self, collection_ids, cancel, on_status=lambda text: None):
        ids = list(dict.fromkeys(_identifier(value) for value in collection_ids))
        if not ids:
            return []
        self._verify_login(cancel)
        videos = {}
        skipped = 0
        for index, folder_id in enumerate(ids, 1):
            if folder_id not in self._folders:
                raise FavoritesError('所选收藏夹不在当前列表中，请刷新收藏夹后重试。')
            self._prepare_folders(cancel)
            self._verify_login(cancel)
            # Opening the selected folder also lets the official page handle
            # runtime signing and load later pages when direct fetch is blocked.
            title = self._folders[folder_id]['title']
            deadline = monotonic() + 15
            while not self._click_text(title) and monotonic() < deadline:
                _check_cancel(cancel)
                self._page.mouse.move(850, 600)
                self._page.mouse.wheel(0, 1200)
                self._page.wait_for_timeout(500)
            self._page.wait_for_timeout(500)
            for rows in self._pages(VIDEOS_API, 'aweme_list', folder_id, cancel):
                for row in rows:
                    if not isinstance(row, dict):
                        raise FavoritesError('抖音返回了无法识别的视频条目，当前结果不会导入。')
                    video_id = _identifier(row.get('aweme_id'))
                    if row.get('images') or row.get('aweme_type') in (2, 68, 150):
                        skipped += 1
                        continue
                    if video_id not in videos:
                        videos[video_id] = {
                            'video_id': video_id,
                            'title': str(row.get('desc') or f'抖音视频 {video_id}').strip(),
                            'source_url': HOME + '/video/' + video_id,
                            'collection_ids': [],
                        }
                    if folder_id not in videos[video_id]['collection_ids']:
                        videos[video_id]['collection_ids'].append(folder_id)
                on_status(f'正在读取收藏夹 {index}/{len(ids)}，已获取 {len(videos)} 个不重复视频链接…')
        on_status(f'读取完成：{len(videos)} 个视频链接，跳过 {skipped} 条图文内容。')
        _check_cancel(cancel)
        return list(videos.values())

    def close(self):
        context, playwright = self._context, self._playwright
        self._page = self._context = self._playwright = None
        self._observed.clear()
        try:
            if context is not None:
                context.close()
        finally:
            if playwright is not None:
                playwright.stop()
