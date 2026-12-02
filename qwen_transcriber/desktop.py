"""Tkinter desktop interface for Windows dictation and file transcription."""
import argparse
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, SimpleQueue
from tempfile import TemporaryDirectory
from threading import Thread
import tkinter as tk
from tkinter import filedialog, font, messagebox, ttk

from .desktop_runtime import DesktopRuntime, Job
from .transcript_zip import write_transcript_zip
from .media_library import load_audio_metadata, save_transcript, write_media_bundle


MODELS = {
    '千问 1.7B · vLLM 流式': 'vllm',
    'Whisper Turbo · 流式': 'whisper-turbo',
    '千问 1.7B · 松手后转写': 'qwen17',
}
FILE_MODELS = {'千问 1.7B': 'qwen17', 'Whisper Turbo': 'whisper-turbo'}
# Taste Skill software palette "candy-on-black", adapted to a native Tk window.
BACKGROUND = '#000000'
SURFACE = '#0D0D0D'
FIELD = '#181818'
BORDER = '#333333'
INK = '#FFFFFF'
MUTED = '#999999'
ACCENT = '#93F1F7'


def configure_theme(root):
    families = font.families(root)
    sans = 'Microsoft YaHei UI'
    mono = 'IBM Plex Mono' if 'IBM Plex Mono' in families else 'Consolas'
    font.nametofont('TkDefaultFont').configure(family=sans, size=10)
    font.nametofont('TkTextFont').configure(family=sans, size=12)
    style = ttk.Style(root)
    style.theme_use('clam')
    style.configure('TFrame', background=SURFACE)
    style.configure('Page.TFrame', background=BACKGROUND)
    style.configure('TLabel', background=SURFACE, foreground=INK)
    style.configure('Heading.TLabel', font=(sans, 14, 'bold'))
    style.configure('Hint.TLabel', foreground=MUTED)
    style.configure('Key.TLabel', background=FIELD, foreground=ACCENT, font=(mono, 11), padding=(12, 6))
    style.configure('TSeparator', background=BORDER)
    style.configure('TCheckbutton', background=SURFACE, foreground=INK, indicatorbackground=FIELD,
                    indicatorforeground=ACCENT, indicatorcolor=FIELD, bordercolor=BORDER)
    style.map('TCheckbutton', background=[('active', SURFACE)], foreground=[('disabled', MUTED)],
              indicatorbackground=[('selected', ACCENT)], indicatorforeground=[('selected', BACKGROUND)])
    style.configure('TNotebook', background=SURFACE, borderwidth=0, padding=0,
                    bordercolor=SURFACE, lightcolor=SURFACE, darkcolor=SURFACE)
    style.configure('TNotebook.Tab', padding=(12, 9), foreground=MUTED, background=SURFACE,
                    borderwidth=0, bordercolor=SURFACE, lightcolor=SURFACE, darkcolor=SURFACE)
    style.map('TNotebook.Tab', background=[('selected', FIELD), ('active', '#242424')],
              foreground=[('selected', ACCENT), ('active', INK)])
    style.configure('TEntry', fieldbackground=FIELD, foreground=INK, bordercolor=BORDER,
                    lightcolor=BORDER, darkcolor=BORDER, insertcolor=INK, padding=8)
    style.map('TEntry', bordercolor=[('focus', ACCENT)], fieldbackground=[('disabled', SURFACE)])
    style.configure('TCombobox', fieldbackground=FIELD, foreground=INK, background=FIELD,
                    bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER, arrowcolor=MUTED, padding=7)
    style.map('TCombobox', fieldbackground=[('readonly', FIELD), ('disabled', SURFACE)],
              foreground=[('disabled', MUTED)], bordercolor=[('focus', ACCENT)],
              selectbackground=[('readonly', FIELD)], selectforeground=[('readonly', INK)])
    root.option_add('*TCombobox*Listbox.background', FIELD)
    root.option_add('*TCombobox*Listbox.foreground', INK)
    root.option_add('*TCombobox*Listbox.selectBackground', ACCENT)
    root.option_add('*TCombobox*Listbox.selectForeground', BACKGROUND)
    style.configure('TButton', padding=(12, 8), background=FIELD, foreground=INK, bordercolor=BORDER,
                    lightcolor=FIELD, darkcolor=FIELD, focuscolor=ACCENT)
    style.map('TButton', background=[('pressed', '#292929'), ('active', '#242424')],
              foreground=[('disabled', MUTED)])
    style.configure('Primary.TButton', background=ACCENT, foreground=BACKGROUND, bordercolor=ACCENT,
                    lightcolor=ACCENT, darkcolor=ACCENT, focuscolor=BACKGROUND, font=(sans, 10, 'bold'))
    style.map('Primary.TButton', background=[('disabled', FIELD), ('pressed', '#6BC1C8'), ('active', '#B9FAFE')],
              foreground=[('disabled', MUTED)])
    style.configure('TScrollbar', background=BORDER, troughcolor=FIELD, arrowcolor=MUTED,
                    bordercolor=FIELD, lightcolor=FIELD, darkcolor=FIELD, relief='flat')
    style.configure('Treeview', background=FIELD, fieldbackground=FIELD, foreground=INK,
                    bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER, rowheight=25)
    style.configure('Treeview.Heading', background=SURFACE, foreground=MUTED,
                    bordercolor=BORDER, lightcolor=SURFACE, darkcolor=SURFACE)
    style.map('Treeview', background=[('selected', ACCENT)], foreground=[('selected', BACKGROUND)])


@dataclass
class FileItem:
    path: Path
    state: str = '待处理'
    raw: str = ''
    result: str = ''
    note: str = ''
    metadata: dict | None = None


class DesktopApp:
    def __init__(self, root, runtime):
        self.root = root
        self.runtime_path = runtime
        self.events = SimpleQueue()
        self.active = None
        self.closing = False
        self.failed = False
        self.raw = ''
        self.result = ''
        self.files = []
        self.batch_running = False
        self.models = {}
        self.download_window = None

        root.title('本地语音转写')
        root.geometry('920x700')
        root.minsize(800, 680)
        root.configure(background=BACKGROUND)
        root.protocol('WM_DELETE_WINDOW', self.close)
        configure_theme(root)

        header = tk.Frame(root, background=BACKGROUND)
        header.pack(fill='x', padx=24, pady=(20, 16))
        tk.Label(header, text='本地语音转写', bg=BACKGROUND, fg=INK, padx=0, pady=0,
                 font=('Microsoft YaHei UI', 22, 'bold')).pack(side='left')
        body = ttk.Frame(root, style='Page.TFrame', padding=(24, 0, 24, 24))
        body.pack(fill='both', expand=True)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)
        controls = ttk.Frame(body, padding=16)
        controls.grid(row=0, column=0, sticky='nsew', padx=(0, 12))
        transcript = ttk.Frame(body, padding=16)
        transcript.grid(row=0, column=1, sticky='nsew')
        self.tabs = ttk.Notebook(controls, width=258)
        self.tabs.pack(fill='x')
        self.tabs.enable_traversal()
        self.dictation_tab = ttk.Frame(self.tabs, padding=(0, 12, 0, 0))
        self.file_tab = ttk.Frame(self.tabs, padding=(0, 12, 0, 0))
        self.tabs.add(self.dictation_tab, text='键盘听写')
        self.tabs.add(self.file_tab, text='文件转写')
        self.tabs.bind('<<NotebookTabChanged>>', self.mode_changed)

        available = DesktopRuntime(runtime, self.events)
        self.models = available.resident.active()
        self.can_preload = runtime is not None
        models = tuple(name for name, code in MODELS.items() if code != 'vllm' or available.has_vllm)
        self.model = tk.StringVar(value=models[0])
        self.key = tk.StringVar(value='F8')
        self.file_model = tk.StringVar(value=next(iter(FILE_MODELS)))
        self.correct = tk.BooleanVar(value=False)
        self.context = tk.StringVar()
        self.status = tk.StringVar(value='尚未启动')
        self.resident_status = tk.StringVar()
        self.result_note = tk.StringVar()
        self.show_raw = tk.BooleanVar(value=False)
        self.hint = tk.StringVar()

        self.dictation_tab.columnconfigure(0, weight=1)
        ttk.Label(self.dictation_tab, text='识别模型').grid(row=0, column=0, columnspan=2, sticky='w')
        self.model_box = ttk.Combobox(self.dictation_tab, textvariable=self.model, values=models, state='readonly')
        self.model_box.grid(row=1, column=0, columnspan=2, sticky='ew', pady=(4, 12))
        self.model_box.bind('<<ComboboxSelected>>', self.mode_changed)
        ttk.Label(self.dictation_tab, text='听写快捷键').grid(row=2, column=0, sticky='w')
        self.key_box = ttk.Combobox(self.dictation_tab, textvariable=self.key,
                                   values=tuple(f'F{i}' for i in range(6, 13)), width=5, state='readonly')
        self.key_box.grid(row=2, column=1, sticky='e')
        ttk.Label(self.dictation_tab, textvariable=self.hint, style='Hint.TLabel', wraplength=250).grid(
            row=3, column=0, columnspan=2, sticky='w', pady=(8, 0))

        self.file_tab.columnconfigure(0, weight=1)
        ttk.Label(self.file_tab, text='识别模型').grid(row=0, column=0, columnspan=2, sticky='w')
        self.file_box = ttk.Combobox(self.file_tab, textvariable=self.file_model,
                                     values=tuple(FILE_MODELS), state='readonly')
        self.file_box.grid(row=1, column=0, columnspan=2, sticky='ew', pady=(4, 12))
        file_actions = ttk.Frame(self.file_tab)
        file_actions.grid(row=2, column=0, sticky='ew', pady=(0, 8))
        self.browse_button = ttk.Button(file_actions, text='添加文件…', command=self.browse)
        self.browse_button.pack(side='left')
        self.clear_button = ttk.Button(file_actions, text='清空', command=self.clear_files, state='disabled')
        self.clear_button.pack(side='right')
        self.douyin_button = ttk.Button(self.file_tab, text='批量下载抖音音频…', command=self.open_downloads)
        self.douyin_button.grid(row=4, column=0, sticky='ew', pady=(8, 0))
        file_list_frame = ttk.Frame(self.file_tab)
        file_list_frame.grid(row=3, column=0, sticky='ew')
        self.file_list = ttk.Treeview(file_list_frame, columns=('state',), height=3, selectmode='browse')
        self.file_list.heading('#0', text='音频 / 视频', anchor='w')
        self.file_list.heading('state', text='状态')
        self.file_list.column('#0', width=168, minwidth=80)
        self.file_list.column('state', width=64, stretch=False, anchor='center')
        file_scroll = ttk.Scrollbar(file_list_frame, command=self.file_list.yview)
        file_scroll.pack(side='right', fill='y')
        self.file_list.configure(yscrollcommand=file_scroll.set)
        self.file_list.pack(side='left', fill='x', expand=True)
        self.file_list.bind('<<TreeviewSelect>>', self.file_selected)

        ttk.Separator(controls).pack(fill='x', pady=6)
        options = ttk.Frame(controls)
        options.pack(fill='x')
        self.correction_box = ttk.Checkbutton(options, text='启用本地纠错',
                                              variable=self.correct, command=self.update_context)
        self.correction_box.pack(anchor='w')
        ttk.Label(options, text='场景和术语', style='Hint.TLabel').pack(anchor='w', pady=(6, 4))
        self.context_box = ttk.Entry(options, textvariable=self.context, width=26)
        self.context_box.pack(fill='x')

        line = ttk.Frame(transcript)
        line.pack(fill='x', pady=(0, 12))
        ttk.Label(line, text='转写稿', style='Heading.TLabel').pack(side='left')
        self.badge = ttk.Label(line, textvariable=self.key, style='Key.TLabel')
        self.badge.pack(side='right')
        ttk.Label(line, textvariable=self.result_note, style='Hint.TLabel').pack(side='right')
        output_frame = ttk.Frame(transcript)
        output_frame.pack(fill='both', expand=True)
        self.output = tk.Text(output_frame, height=5, wrap='word', background=FIELD, foreground=INK,
                              font='TkTextFont', spacing1=4, spacing3=6,
                              selectbackground=ACCENT, selectforeground=BACKGROUND,
                              padx=16, pady=14, relief='flat', highlightthickness=1,
                              highlightbackground=BORDER, highlightcolor=ACCENT, state='disabled')
        self.output.tag_configure('placeholder', foreground=MUTED)
        scroll = ttk.Scrollbar(output_frame, command=self.output.yview)
        def update_scroll(first, last):
            scroll.set(first, last)
            if float(first) == 0 and float(last) == 1:
                scroll.pack_forget()
            elif not scroll.winfo_manager():
                scroll.pack(side='right', fill='y', before=self.output)

        self.output.configure(yscrollcommand=update_scroll)
        self.output.pack(side='left', fill='both', expand=True)
        line = ttk.Frame(transcript)
        line.pack(fill='x', pady=(12, 0))
        self.raw_button = ttk.Checkbutton(line, text='查看原稿', variable=self.show_raw,
                                          command=self.render_result, state='disabled')
        self.raw_button.pack(side='left')
        self.save_button = ttk.Button(line, text='保存 TXT', command=self.save, state='disabled')
        self.save_button.pack(side='right')
        self.copy_button = ttk.Button(line, text='复制', width=6, command=self.copy, state='disabled')
        self.copy_button.pack(side='right', padx=(0, 8))
        self.zip_button = ttk.Button(line, text='打包下载 ZIP', command=self.save_zip, state='disabled')

        footer = ttk.Frame(controls)
        footer.pack(side='bottom', fill='x', pady=(16, 0))
        ttk.Label(footer, textvariable=self.status, style='Hint.TLabel', wraplength=258).pack(
            anchor='w', pady=(0, 8))
        actions = ttk.Frame(footer)
        actions.pack(fill='x')
        self.start_button = ttk.Button(actions, text='启动听写', style='Primary.TButton', command=self.start)
        self.start_button.pack(side='left', fill='x', expand=True)
        self.stop_button = ttk.Button(actions, text='停止', command=self.stop, state='disabled')
        self.stop_button.pack(side='right', padx=(8, 0))
        model_controls = ttk.Frame(header, style='Page.TFrame')
        model_controls.pack(side='right')
        self.unload_button = ttk.Button(model_controls, text='卸载模型',
                                        command=lambda: self.run_job(Job('vllm', action='unload')))
        self.unload_button.pack(side='right')
        self.preload_button = ttk.Button(model_controls, text='预加载', command=self.preload)
        self.preload_button.pack(side='right', padx=(8, 8))
        ttk.Label(model_controls, textvariable=self.resident_status, background=BACKGROUND,
                  style='Hint.TLabel').pack(side='right')
        self.update_resident(self.models)
        self.mode_changed()
        self.update_context()
        root.after(80, self.poll)

    @property
    def file_mode(self):
        return self.tabs.select() == str(self.file_tab)

    def mode_changed(self, event=None):
        if MODELS[self.model.get()] == 'vllm':
            hint = ('千问已加载，可直接启动听写。' if self.models.get('vllm', {}).get('ready')
                    else '首次加载后，千问会保留在后台。')
        else:
            hint = '启动后切到要打字的窗口，按住快捷键说话。'
        self.hint.set(hint)
        self.start_button.configure(text='开始转写' if self.file_mode else '启动听写')
        if self.file_mode:
            self.badge.pack_forget()
            if not self.zip_button.winfo_manager():
                self.zip_button.pack(side='right', before=self.save_button, padx=(8, 0))
        else:
            self.badge.pack(side='right')
            self.zip_button.pack_forget()
        if event is not None:
            self.show_raw.set(False)
        self.render_result()

    def update_context(self):
        self.context_box.configure(state='normal' if self.correct.get() and self.active is None else 'disabled')

    def browse(self):
        paths = filedialog.askopenfilenames(title='选择音频或视频', parent=self.root,
                                            filetypes=[('音频和视频', '*.wav *.m4a *.mp3 *.flac *.mp4 *.mkv *.mov *.webm'),
                                                       ('全部文件', '*.*')])
        self.add_files(paths)

    def add_files(self, paths):
        known = {entry.path for entry in self.files}
        for path in map(Path, paths):
            if path not in known:
                index = len(self.files)
                item = FileItem(path)
                try:
                    item.metadata = load_audio_metadata(path)
                except (OSError, ValueError) as error:
                    messagebox.showwarning('元数据读取失败', f'{path.name}\n{error}', parent=self.root)
                self.files.append(item)
                self.file_list.insert('', 'end', iid=str(index), text=path.name, values=(item.state,))
                known.add(path)
        if self.files:
            self.clear_button.configure(state='normal')
            if not self.file_list.selection():
                self.file_list.selection_set('0')
                self.render_result()

    def open_downloads(self):
        if self.download_window is not None and self.download_window.window.winfo_exists():
            self.download_window.window.lift()
            return
        from .download_window import DownloadWindow

        self.download_window = DownloadWindow(self.root, self.import_downloads)

    def import_downloads(self, records):
        if self.active is not None:
            messagebox.showinfo('正在转写', '当前任务结束后即可加入下载的音频。', parent=self.root)
            return False
        self.add_files([record['audio_path'] for record in records])
        self.tabs.select(self.file_tab)
        self.status.set(f'已加入 {len(records)} 段下载的音频，点击「开始转写」')
        return True

    def clear_files(self):
        self.file_list.delete(*self.file_list.get_children())
        self.files.clear()
        self.clear_button.configure(state='disabled')
        self.status.set('请选择音频或视频')
        self.render_result()

    def selected_file(self):
        selected = self.file_list.selection()
        return self.files[int(selected[0])] if selected else None

    def file_selected(self, event):
        if self.file_mode:
            self.show_raw.set(False)
            self.render_result()

    def busy(self, active):
        for control in (self.model_box, self.key_box, self.file_box):
            control.configure(state='disabled' if active else 'readonly')
        for control in (self.browse_button, self.correction_box, self.start_button, self.douyin_button):
            control.configure(state='disabled' if active else 'normal')
        self.clear_button.configure(state='disabled' if active or not self.files else 'normal')
        self.stop_button.configure(state='normal' if active else 'disabled')
        self.update_context()
        self.update_resident_buttons()

    def update_resident_buttons(self):
        idle = self.active is None
        self.preload_button.configure(state='normal' if idle and self.can_preload else 'disabled')
        self.unload_button.configure(state='normal' if idle and self.models else 'disabled')

    def update_resident(self, models):
        self.models = models
        labels = [('千问', 'vllm'), ('Whisper', 'whisper'), ('纠错', 'corrector')]
        detail = [f"{label}{' GPU 待命' if models[name]['ready'] else '加载中'}"
                  for label, name in labels if name in models]
        self.resident_status.set(' · '.join(detail) if detail else '模型未加载')
        self.update_resident_buttons()

    def start(self):
        if self.active is not None:
            return
        if self.file_mode and not self.files:
            messagebox.showwarning('请选择文件', '请先选择要转写的音频或视频。', parent=self.root)
            return
        sources = tuple(item.path for item in self.files) if self.file_mode else ()
        self.batch_running = bool(sources)
        if self.batch_running:
            for index, source in enumerate(sources):
                self.files[index] = FileItem(source, metadata=self.files[index].metadata)
                self.file_list.set(str(index), 'state', '待处理')
            self.show_raw.set(False)
            self.render_result()
        job = Job(self.selected_model(), int(self.key.get()[1:]), self.correct.get(),
                  self.context.get().strip(), sources=sources)
        self.run_job(job)

    def selected_model(self):
        return FILE_MODELS[self.file_model.get()] if self.file_mode else MODELS[self.model.get()]

    def preload(self):
        self.run_job(Job(self.selected_model(), correction=self.correct.get(), action='preload'))

    def run_job(self, job):
        if self.active is not None:
            return
        self.active = DesktopRuntime(self.runtime_path, self.events)
        self.failed = False
        self.busy(True)
        self.status.set('正在准备…')
        Thread(target=self.active.run, args=(job,), daemon=True).start()

    def stop(self):
        if self.active is not None:
            self.active.cancel.set()
            self.stop_button.configure(state='disabled')
            self.status.set('正在停止…')

    def close(self):
        if self.download_window is not None and self.download_window.window.winfo_exists():
            if not self.download_window.closing:
                self.download_window.close()
            self.root.after(100, self.close)
            return
        if self.active is None:
            self.root.destroy()
        else:
            self.closing = True
            self.stop()

    def render_result(self):
        item = self.selected_file() if self.file_mode else None
        raw, result = (item.raw, item.result) if item else (self.raw, self.result)
        if self.file_mode and item is None:
            raw = result = ''
        can_show_raw = bool(raw and raw != result)
        if not can_show_raw:
            self.show_raw.set(False)
        self.raw_button.configure(state='normal' if can_show_raw else 'disabled')
        self.result_note.set(item.note if item and item.state == '已完成' else '')
        value = raw if self.show_raw.get() else result
        self.output.configure(state='normal')
        self.output.delete('1.0', 'end')
        if value:
            self.output.insert('1.0', value)
        else:
            if item:
                hint = item.note or ('未识别到可转写的语音。' if item.state == '已完成' else item.state)
            elif self.file_mode:
                hint = '添加音频或视频，点击「开始转写」。'
            else:
                hint = '启动听写后，切到要输入的窗口。\n按住快捷键说话，松手提交。'
            self.output.insert('1.0', hint, 'placeholder')
        self.output.configure(state='disabled')
        for button in (self.copy_button, self.save_button):
            button.configure(state='normal' if value else 'disabled')
        self.zip_button.configure(state='normal' if any(item.state == '已完成' for item in self.files)
                                  else 'disabled')

    def set_result(self, text, raw=''):
        self.result, self.raw = text, raw
        if not self.file_mode:
            self.show_raw.set(False)
            self.render_result()

    def copy(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.output.get('1.0', 'end-1c'))
        self.status.set('已复制')

    def save(self):
        item = self.selected_file() if self.file_mode else None
        text = self.output.get('1.0', 'end-1c')
        path = filedialog.asksaveasfilename(title='保存转写结果', defaultextension='.txt',
                                             initialfile=f'{item.path.stem}.txt' if item else '',
                                             filetypes=[('文本文件', '*.txt')])
        if path:
            try:
                Path(path).write_text(text, encoding='utf-8')
                self.status.set('已保存 TXT')
            except OSError as error:
                messagebox.showerror('保存失败', str(error), parent=self.root)

    def save_zip(self):
        transcripts = [(item.path, item.result) for item in self.files if item.state == '已完成']
        if not transcripts:
            return
        path = filedialog.asksaveasfilename(title='打包下载转写结果', defaultextension='.zip',
                                             initialfile='转写结果.zip', filetypes=[('ZIP 压缩包', '*.zip')],
                                             parent=self.root)
        if path:
            try:
                completed = [item for item in self.files if item.state == '已完成']
                if any(item.metadata for item in completed):
                    with TemporaryDirectory(prefix='transcript-export-') as directory:
                        records = []
                        for index, item in enumerate(completed):
                            text = Path(directory) / f'{index}.txt'
                            text.write_bytes(item.result.encode('utf-8'))
                            record = dict(item.metadata or {'title': item.path.stem,
                                          'audio_path': str(item.path.resolve()), 'source_url': '',
                                          'duration_seconds': ''})
                            record['transcript_path'] = str(text)
                            records.append(record)
                        write_media_bundle(Path(path), records)
                else:
                    write_transcript_zip(Path(path), transcripts)
                self.status.set(f'已打包 {len(transcripts)} 份转写稿')
            except (OSError, ValueError) as error:
                messagebox.showerror('打包失败', str(error), parent=self.root)

    def update_file(self, message):
        index = message['index']
        item = self.files[index]
        event = message['event']
        if event == 'file_started':
            item.state = '转写中'
            self.status.set(f'正在转写 {index + 1}/{len(self.files)}')
        elif event == 'file_failed':
            item.state, item.note = '失败', message['text']
        else:
            report = message['report']
            correction = report.get('correction', {})
            item.raw = report['raw_text']
            item.result = correction.get('text', item.raw)
            item.note = '部分纠错建议已跳过' if correction.get('rejected') else ''
            item.state = '已完成'
            if item.metadata:
                try:
                    item.metadata = save_transcript(item.metadata, item.result, report)
                except (OSError, ValueError) as error:
                    # A ZIP of this run must not attach audit files from a prior run.
                    item.metadata = {field: value for field, value in item.metadata.items()
                                     if field not in ('raw_transcript_path', 'report_path')}
                    item.note = f'转写稿与原始记录自动保存失败，可单独保存或打包导出转写稿。{error}'
            self.zip_button.configure(state='normal')
        self.file_list.set(str(index), 'state', item.state)
        if self.file_mode and self.selected_file() is item:
            self.render_result()

    def finish_batch(self, cancelled):
        for index, item in enumerate(self.files):
            if item.state in ('待处理', '转写中'):
                item.state = '已停止' if cancelled else '未处理'
                self.file_list.set(str(index), 'state', item.state)
        completed = sum(item.state == '已完成' for item in self.files)
        failed = sum(item.state == '失败' for item in self.files)
        if not self.failed:
            self.status.set(f'{"已停止" if cancelled else "处理结束"} · 完成 {completed}/{len(self.files)} · 失败 {failed}')
        self.batch_running = False

    def poll(self):
        while True:
            try:
                message = self.events.get_nowait()
            except Empty:
                break
            event = message['event']
            if event in ('status', 'error', 'warning'):
                self.status.set(message['text'])
            elif event == 'resident':
                self.update_resident(message['models'])
                self.mode_changed()
            elif event == 'ready':
                self.status.set(f"听写已就绪 · 按住 F{message['key']} 说话")
            elif event == 'recording':
                self.status.set('正在听写… 松手提交')
            elif event == 'result':
                self.set_result(message['text'])
                self.status.set('已输入到目标窗口' if message['inserted'] else '已识别 · 结果可复制')
            elif event in ('file_started', 'file_result', 'file_failed'):
                self.update_file(message)
            elif event == 'failed':
                self.failed = True
                self.status.set('启动或转写失败')
                if not self.closing:
                    messagebox.showerror('本地语音转写', message['text'], parent=self.root)
            elif event == 'done':
                self.active = None
                if self.closing:
                    self.root.destroy()
                    return
                if self.batch_running:
                    self.finish_batch(message['cancelled'])
                elif message['cancelled']:
                    self.status.set('已停止 · 模型留在后台' if self.models else '已停止')
                elif not self.failed and self.status.get().startswith('正在'):
                    self.status.set('已结束')
                self.busy(False)
                self.update_resident(message['models'])
                self.mode_changed()
        self.root.after(80, self.poll)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runtime', type=Path, help='Installed local model and Python runtime directory')
    args = parser.parse_args()
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateMutexW.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR)
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    mutex = kernel.CreateMutexW(None, False, 'Local\\LocalQwenTranscriberDesktop')
    if not mutex:
        raise ctypes.WinError(ctypes.get_last_error())
    if ctypes.get_last_error() == 183:
        kernel.CloseHandle(mutex)
        user32 = ctypes.windll.user32
        user32.FindWindowW.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR)
        user32.FindWindowW.restype = wintypes.HWND
        window = user32.FindWindowW(None, '本地语音转写')
        if window:
            user32.ShowWindow.argtypes = (wintypes.HWND, ctypes.c_int)
            user32.SetForegroundWindow.argtypes = (wintypes.HWND,)
            user32.ShowWindow(window, 9)
            user32.SetForegroundWindow(window)
        return
    try:
        root = tk.Tk()
        if args.runtime is not None and not args.runtime.is_dir():
            messagebox.showerror('找不到运行环境', str(args.runtime), parent=root)
            root.destroy()
            return
        DesktopApp(root, args.runtime.resolve() if args.runtime else None)
        root.mainloop()
    finally:
        kernel.CloseHandle(mutex)


if __name__ == '__main__':
    main()
