"""Batch Douyin audio acquisition with a persistent local manifest."""
from datetime import datetime
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .douyin_download import download_audio, parse_links
from .media_library import save_download_metadata, write_media_bundle


class DownloadWindow:
    def __init__(self, parent, on_import):
        self.window = tk.Toplevel(parent)
        self.window.title('批量下载抖音音频')
        self.window.geometry('820x650')
        self.window.minsize(720, 620)
        self.window.configure(background='#0D0D0D')
        self.window.protocol('WM_DELETE_WINDOW', self.close)
        self.on_import = on_import
        self.favorites_window = None
        self.events = SimpleQueue()
        self.cancel = Event()
        self.running = False
        self.closing = False
        self.records = []
        self.row_details = {}
        self.destination = tk.StringVar(value=str(Path.home() / 'Downloads' / '抖音音频'))
        self.status = tk.StringVar(value='每行一个抖音链接，也可直接粘贴多段分享文案。')
        self.detail = tk.StringVar()
        body = ttk.Frame(self.window, padding=20)
        body.pack(fill='both', expand=True)
        source = ttk.Frame(body)
        source.pack(fill='x')
        ttk.Label(source, text='抖音链接', style='Heading.TLabel').pack(side='left')
        self.favorites_button = ttk.Button(source, text='从收藏夹导入…', command=self.open_favorites)
        self.favorites_button.pack(side='right')
        self.links = tk.Text(body, height=5, wrap='word', background='#181818', foreground='white',
                             insertbackground='white', relief='flat', padx=10, pady=8)
        self.links.pack(fill='x', pady=(8, 12))
        folder = ttk.Frame(body)
        folder.pack(fill='x')
        ttk.Label(folder, text='保存到').pack(side='left', padx=(0, 8))
        self.folder_entry = ttk.Entry(folder, textvariable=self.destination)
        self.folder_entry.pack(side='left', fill='x', expand=True)
        self.folder_button = ttk.Button(folder, text='选择目录…', command=self.choose_folder)
        self.folder_button.pack(side='right', padx=(8, 0))
        ttk.Label(body, text='通过 SnapTik 获取音频，每批建立独立目录并保存元数据表。',
                  style='Hint.TLabel').pack(anchor='w', pady=(8, 12))
        table = ttk.Frame(body)
        table.pack(fill='both', expand=True)
        self.table = ttk.Treeview(table, columns=('duration', 'status'), selectmode='browse', height=6)
        self.table.heading('#0', text='标题 / 链接', anchor='w')
        self.table.heading('duration', text='时长')
        self.table.heading('status', text='状态')
        self.table.column('#0', width=390)
        self.table.column('duration', width=70, stretch=False, anchor='center')
        self.table.column('status', width=90, stretch=False, anchor='center')
        scroll = ttk.Scrollbar(table, command=self.table.yview)
        scroll.pack(side='right', fill='y')
        self.table.configure(yscrollcommand=scroll.set)
        self.table.pack(side='left', fill='both', expand=True)
        self.table.bind('<<TreeviewSelect>>', self.show_detail)
        ttk.Label(body, textvariable=self.detail, wraplength=730, style='Hint.TLabel').pack(
            fill='x', pady=(8, 0))
        ttk.Label(body, textvariable=self.status, wraplength=730).pack(fill='x', pady=12)
        actions = ttk.Frame(body)
        actions.pack(fill='x')
        self.start_button = ttk.Button(actions, text='下载音频', style='Primary.TButton', command=self.start)
        self.start_button.pack(side='left')
        self.stop_button = ttk.Button(actions, text='停止', command=self.cancel.set, state='disabled')
        self.stop_button.pack(side='left', padx=8)
        self.import_button = ttk.Button(actions, text='加入文件转写', command=self.import_files, state='disabled')
        self.import_button.pack(side='right')
        self.zip_button = ttk.Button(actions, text='打包音频和元数据', command=self.save_zip, state='disabled')
        self.zip_button.pack(side='right', padx=8)
        self.window.after(80, self.poll)

    def open_favorites(self):
        if self.running or self.closing:
            return
        if self.favorites_window is not None and self.favorites_window.window.winfo_exists():
            self.favorites_window.window.lift()
            return
        from .favorites_window import FavoritesWindow

        self.favorites_window = FavoritesWindow(self.window, self.import_favorites)

    def import_favorites(self, videos):
        if self.running or self.closing:
            self.status.set('当前下载结束后即可导入收藏夹链接。')
            return False
        existing = parse_links(self.links.get('1.0', 'end-1c'))
        merged = parse_links('\n'.join([*existing, *(video['source_url'] for video in videos)]))
        added = len(merged) - len(existing)
        self.links.delete('1.0', 'end')
        self.links.insert('1.0', '\n'.join(merged))
        self.status.set(f'已导入 {added} 条新链接，共 {len(merged)} 条；点击「下载音频」继续。')
        return True

    def choose_folder(self):
        folder = filedialog.askdirectory(parent=self.window, title='选择音频保存目录')
        if folder:
            self.destination.set(folder)

    def start(self):
        if self.running:
            return
        try:
            urls = parse_links(self.links.get('1.0', 'end-1c'))
            if not urls:
                raise ValueError('请粘贴有效的抖音视频链接。')
            if not self.destination.get().strip():
                raise ValueError('请选择保存目录。')
            directory = Path(self.destination.get()).expanduser().resolve() / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
            directory.mkdir(parents=True)
        except (OSError, ValueError) as error:
            messagebox.showerror('无法开始下载', str(error), parent=self.window)
            return
        self.records = []
        self.row_details = {}
        self.table.delete(*self.table.get_children())
        self.detail.set('')
        for index, url in enumerate(urls):
            self.table.insert('', 'end', iid=str(index), text=url, values=('', '待下载'))
            self.row_details[str(index)] = url
        self.cancel.clear()
        self.running = True
        self.set_controls()
        Thread(target=self.download_batch, args=(urls, directory), daemon=True).start()

    def download_batch(self, urls, directory):
        records = []
        try:
            for index, url in enumerate(urls):
                if self.cancel.is_set():
                    break
                self.events.put(('started', index, None))
                try:
                    record = download_audio(url, directory, self.cancel)
                    save_download_metadata([*records, record], directory)
                    records.append(record)
                    self.events.put(('downloaded', index, record))
                except Exception as error:
                    self.events.put(('failed', index, str(error)))
        finally:
            self.events.put(('done', None, None))

    def set_controls(self):
        state = 'disabled' if self.running else 'normal'
        for widget in (self.start_button, self.folder_button, self.folder_entry, self.links, self.favorites_button):
            widget.configure(state=state)
        self.stop_button.configure(state='normal' if self.running else 'disabled')
        available = 'normal' if self.records and not self.running else 'disabled'
        self.import_button.configure(state=available)
        self.zip_button.configure(state=available)

    def show_detail(self, event=None):
        selected = self.table.selection()
        self.detail.set(self.row_details.get(selected[0], '') if selected else '')

    def import_files(self):
        if self.on_import(self.records):
            self.close()

    def save_zip(self):
        destination = filedialog.asksaveasfilename(parent=self.window, title='打包音频和元数据',
                    defaultextension='.zip', initialfile='抖音音频.zip', filetypes=[('ZIP 压缩包', '*.zip')])
        if destination:
            try:
                write_media_bundle(Path(destination), self.records)
                self.status.set(f'已打包 {len(self.records)} 段音频和元数据表')
            except (OSError, ValueError) as error:
                messagebox.showerror('打包失败', str(error), parent=self.window)

    def close(self):
        if self.running:
            self.cancel.set()
        self.closing = True
        if self.favorites_window is not None and self.favorites_window.window.winfo_exists():
            self.favorites_window.close()
            self.window.after(100, self.close)
            return
        if self.running:
            self.status.set('正在停止下载…')
        else:
            self.window.destroy()

    def poll(self):
        while True:
            try:
                event, index, value = self.events.get_nowait()
            except Empty:
                break
            if event == 'started':
                self.table.set(str(index), 'status', '下载中')
                self.status.set(f'正在下载 {index + 1}/{len(self.table.get_children())}')
            elif event == 'downloaded':
                self.records.append(value)
                seconds = round(value['duration_seconds'])
                self.table.item(str(index), text=value['title'], values=(f'{seconds // 60}:{seconds % 60:02d}', '已下载'))
                self.row_details[str(index)] = f"{value['source_url']}\n{value['audio_path']}"
            elif event == 'failed':
                self.table.set(str(index), 'status', '已停止' if self.cancel.is_set() else '失败')
                self.row_details[str(index)] += '\n' + value
            elif event == 'done':
                self.running = False
                for row in self.table.get_children():
                    if self.table.set(row, 'status') == '待下载':
                        self.table.set(row, 'status', '已停止')
                if self.closing:
                    self.close()
                    return
                self.status.set(f'下载结束 · 成功 {len(self.records)}/{len(self.table.get_children())}，元数据已保存到音频目录')
                self.set_controls()
            self.show_detail()
        self.window.after(80, self.poll)
