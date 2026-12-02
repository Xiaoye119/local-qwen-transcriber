"""Select Douyin favorite folders and hand their links to the download window."""
from queue import Empty, SimpleQueue
from threading import Event, Thread
import tkinter as tk
from tkinter import messagebox, ttk

from .douyin_favorites import DouyinFavoritesSession, LoginRequired


class FavoritesWindow:
    def __init__(self, parent, on_import):
        self.window = tk.Toplevel(parent)
        self.window.title('从抖音收藏夹导入')
        self.window.geometry('900x670')
        self.window.minsize(800, 600)
        self.window.configure(background='#0D0D0D')
        self.window.protocol('WM_DELETE_WINDOW', self.close)
        self.on_import = on_import
        self.commands = SimpleQueue()
        self.events = SimpleQueue()
        self.cancel = Event()
        self.running = False
        self.closing = False
        self.closed = False
        self.collections = []
        self.selected_ids = set()
        self.videos = []
        self.status = tk.StringVar(value='先登录抖音，读取收藏夹列表。')
        self.selection_text = tk.StringVar(value='尚未读取收藏夹')
        self.preview_text = tk.StringVar(value='视频链接 · 0 条')
        self.detail = tk.StringVar()

        body = ttk.Frame(self.window, padding=20)
        body.pack(fill='both', expand=True)
        header = ttk.Frame(body)
        header.pack(fill='x')
        ttk.Label(header, text='从抖音收藏夹导入', style='Heading.TLabel').pack(side='left')
        self.login_button = ttk.Button(header, text='扫码登录 / 刷新收藏夹', command=self.login)
        self.login_button.pack(side='right')
        ttk.Label(body, text='首次在打开的抖音网页扫码登录。勾选收藏夹后，获取其中全部视频链接。',
                  style='Hint.TLabel', wraplength=830).pack(fill='x', pady=(10, 18))

        panes = ttk.Frame(body)
        panes.pack(fill='both', expand=True)
        panes.columnconfigure(0, weight=2)
        panes.columnconfigure(1, weight=3)
        panes.rowconfigure(1, weight=1)
        folders_header = ttk.Frame(panes)
        folders_header.grid(row=0, column=0, sticky='ew', padx=(0, 14), pady=(0, 8))
        ttk.Label(folders_header, textvariable=self.selection_text).pack(side='left')
        self.clear_button = ttk.Button(folders_header, text='清空', command=self.clear_selection)
        self.clear_button.pack(side='right')
        self.all_button = ttk.Button(folders_header, text='全选', command=self.select_all)
        self.all_button.pack(side='right', padx=(0, 6))
        ttk.Label(panes, textvariable=self.preview_text).grid(row=0, column=1, sticky='w', pady=(0, 8))

        folders_frame = ttk.Frame(panes)
        folders_frame.grid(row=1, column=0, sticky='nsew', padx=(0, 14))
        self.folders = ttk.Treeview(folders_frame, columns=('checked', 'title', 'count'),
                                   show='headings', selectmode='browse')
        self.folders.heading('checked', text='选')
        self.folders.heading('title', text='收藏夹', anchor='w')
        self.folders.heading('count', text='数量')
        self.folders.column('checked', width=38, stretch=False, anchor='center')
        self.folders.column('title', width=170, minwidth=100)
        self.folders.column('count', width=55, stretch=False, anchor='center')
        folders_scroll = ttk.Scrollbar(folders_frame, command=self.folders.yview)
        folders_scroll.pack(side='right', fill='y')
        self.folders.configure(yscrollcommand=folders_scroll.set)
        self.folders.pack(fill='both', expand=True)
        self.folders.bind('<ButtonRelease-1>', self.toggle_collection)
        self.folders.bind('<space>', self.toggle_collection)

        videos_frame = ttk.Frame(panes)
        videos_frame.grid(row=1, column=1, sticky='nsew')
        self.video_list = ttk.Treeview(videos_frame, columns=('title',), show='headings', selectmode='browse')
        self.video_list.heading('title', text='视频标题', anchor='w')
        self.video_list.column('title', width=430, minwidth=240)
        videos_scroll = ttk.Scrollbar(videos_frame, command=self.video_list.yview)
        videos_scroll.pack(side='right', fill='y')
        self.video_list.configure(yscrollcommand=videos_scroll.set)
        self.video_list.pack(fill='both', expand=True)
        self.video_list.bind('<<TreeviewSelect>>', self.show_detail)
        ttk.Label(body, textvariable=self.detail, wraplength=830, style='Hint.TLabel').pack(
            fill='x', pady=(10, 0))
        ttk.Style(self.window).configure('Favorites.Horizontal.TProgressbar',
                                        troughcolor='#181818', background='#91E7EE',
                                        bordercolor='#181818', lightcolor='#91E7EE', darkcolor='#91E7EE')
        self.progress = ttk.Progressbar(body, mode='indeterminate',
                                        style='Favorites.Horizontal.TProgressbar')
        self.progress.pack(fill='x', pady=(12, 8))
        ttk.Label(body, textvariable=self.status, wraplength=830).pack(fill='x', pady=(0, 12))
        actions = ttk.Frame(body)
        actions.pack(fill='x')
        self.fetch_button = ttk.Button(actions, text='获取所选收藏夹的视频', command=self.fetch)
        self.fetch_button.pack(side='left')
        self.stop_button = ttk.Button(actions, text='停止', command=self.stop)
        self.stop_button.pack(side='left', padx=8)
        self.import_button = ttk.Button(actions, text='加入下载列表', style='Primary.TButton',
                                        command=self.import_links)
        self.import_button.pack(side='right')
        self.set_controls()
        self.worker = Thread(target=self.run_worker, daemon=True)
        self.worker.start()
        self.window.after(80, self.poll)

    def run_worker(self):
        session = None
        try:
            while True:
                operation, value = self.commands.get()
                if operation == 'close':
                    break
                try:
                    if self.cancel.is_set():
                        raise InterruptedError()
                    if session is None:
                        session = DouyinFavoritesSession()
                    report = lambda text: self.events.put(('progress', text))
                    if operation == 'login':
                        result = session.login(self.cancel, on_status=report)
                        event = 'collections'
                    else:
                        result = session.get_videos(value, self.cancel, on_status=report)
                        event = 'videos'
                    if self.cancel.is_set():
                        raise InterruptedError()
                    self.events.put((event, result))
                except InterruptedError:
                    self.events.put(('cancelled', None))
                except LoginRequired as error:
                    self.events.put(('login_required', str(error)))
                except Exception as error:
                    self.events.put(('error', str(error)))
                finally:
                    self.events.put(('done', None))
        finally:
            try:
                if session is not None:
                    session.close()
            finally:
                self.events.put(('closed', None))

    def start_operation(self, operation, value=None):
        if self.running or self.closing:
            return
        self.clear_videos()
        self.cancel.clear()
        self.running = True
        self.status.set('正在打开抖音，请在浏览器中完成扫码登录…' if operation == 'login'
                        else '正在读取所选收藏夹的全部视频…')
        self.set_controls()
        self.progress.start(12)
        self.commands.put((operation, value))

    def login(self):
        if self.running or self.closing:
            return
        self.collections = []
        self.selected_ids.clear()
        self.folders.delete(*self.folders.get_children())
        self.selection_text.set('正在读取收藏夹…')
        self.start_operation('login')

    def fetch(self):
        if self.selected_ids:
            ids = [folder['id'] for folder in self.collections if folder['id'] in self.selected_ids]
            self.start_operation('videos', ids)

    def clear_videos(self):
        self.videos = []
        self.video_list.delete(*self.video_list.get_children())
        self.preview_text.set('视频链接 · 0 条')
        self.detail.set('')

    def toggle_collection(self, event):
        if self.running or self.closing:
            return 'break'
        row = self.folders.focus() if event.keysym == 'space' else self.folders.identify_row(event.y)
        if row:
            collection_id = self.collections[int(row)]['id']
            if collection_id in self.selected_ids:
                self.selected_ids.remove(collection_id)
            else:
                self.selected_ids.add(collection_id)
            self.selection_changed()
        return 'break' if event.keysym == 'space' else None

    def select_all(self):
        if not self.running and not self.closing:
            self.selected_ids = {folder['id'] for folder in self.collections}
            self.selection_changed()

    def clear_selection(self):
        if not self.running and not self.closing:
            self.selected_ids.clear()
            self.selection_changed()

    def selection_changed(self):
        for index, folder in enumerate(self.collections):
            self.folders.set(str(index), 'checked', '✓' if folder['id'] in self.selected_ids else '□')
        self.selection_text.set(f'收藏夹 {len(self.collections)} · 已选 {len(self.selected_ids)}')
        self.clear_videos()
        self.set_controls()

    def show_detail(self, event=None):
        selected = self.video_list.selection()
        self.detail.set(self.videos[int(selected[0])]['source_url'] if selected else '')

    def import_links(self):
        if self.running or self.closing or not self.videos:
            return
        if self.on_import(list(self.videos)):
            self.close()

    def stop(self):
        if self.running and not self.closing:
            self.cancel.set()
            self.status.set('正在停止获取…')
            self.stop_button.configure(state='disabled')

    def close(self):
        if self.closed or self.closing:
            return
        self.closing = True
        self.running = True
        self.cancel.set()
        self.status.set('正在关闭登录窗口…')
        self.set_controls()
        self.commands.put(('close', None))

    def set_controls(self):
        idle = not self.running and not self.closing
        self.login_button.configure(state='normal' if idle else 'disabled')
        for button in (self.all_button, self.clear_button):
            button.configure(state='normal' if idle and self.collections else 'disabled')
        self.fetch_button.configure(state='normal' if idle and self.selected_ids else 'disabled')
        self.import_button.configure(state='normal' if idle and self.videos else 'disabled')
        self.stop_button.configure(state='normal' if self.running and not self.closing else 'disabled')

    def poll(self):
        while True:
            try:
                event, value = self.events.get_nowait()
            except Empty:
                break
            if event == 'closed':
                self.closed = True
                self.running = False
                self.progress.stop()
                self.window.destroy()
                return
            if self.closing:
                continue
            if event == 'done':
                self.running = False
                self.progress.stop()
                if self.cancel.is_set():
                    self.clear_videos()
                    self.status.set('已停止。没有加入下载列表，可重新获取。')
                self.set_controls()
            elif self.cancel.is_set():
                continue
            elif event == 'progress':
                self.status.set(value)
            elif event == 'collections':
                self.collections = value
                for index, folder in enumerate(value):
                    count = folder.get('item_count')
                    self.folders.insert('', 'end', iid=str(index), values=('□', folder['title'],
                                        count if count is not None else '—'))
                self.selection_text.set(f'收藏夹 {len(value)} · 已选 0')
                self.status.set(f'已读取 {len(value)} 个收藏夹，请勾选要导入的收藏夹。' if value
                                else '账号中没有可读取的收藏夹。')
            elif event == 'videos':
                self.videos = value
                for index, video in enumerate(value):
                    self.video_list.insert('', 'end', iid=str(index), values=(video['title'],))
                self.preview_text.set(f'视频链接 · {len(value)} 条（已去重）')
                self.status.set(f'已获取 {len(value)} 条视频链接，点击「加入下载列表」继续。' if value
                                else '所选收藏夹中没有可下载的视频。')
            elif event in ('error', 'login_required'):
                if event == 'login_required':
                    self.collections = []
                    self.selected_ids.clear()
                    self.folders.delete(*self.folders.get_children())
                    self.selection_text.set('请重新扫码登录')
                self.status.set(value)
                messagebox.showerror('未能获取收藏内容', value, parent=self.window)
        self.window.after(80, self.poll)
