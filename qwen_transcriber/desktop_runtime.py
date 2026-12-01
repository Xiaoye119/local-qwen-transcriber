"""Run the existing ASR commands and local model services for the desktop app."""
from collections import deque
from dataclasses import dataclass
from http.client import HTTPConnection
import json
import os
from pathlib import Path
from queue import SimpleQueue
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
import time

from .resident import ResidentModels, process_creation


@dataclass(frozen=True)
class Job:
    model: str
    key: int = 8
    correction: bool = False
    context: str = ''
    source: Path | None = None
    action: str = 'use'


class DesktopRuntime:
    def __init__(self, runtime, events):
        self.runtime = runtime
        self.events = events
        self.cancel = Event()
        self.children = []
        self.repo = Path(__file__).resolve().parents[1]
        self.resident = ResidentModels(runtime)

    @property
    def has_vllm(self):
        return self.runtime is not None and (self.runtime / 'vllm-windows-runtime/probe-server.py').is_file()

    @property
    def has_corrector(self):
        return self.runtime is not None and all((self.runtime / 'correction-runtime' / file).is_file()
                                                for file in ('llama/llama-server.exe', 'qwen3.5-2b-q4.gguf'))

    def post(self, event, **details):
        self.events.put({'event': event, **details})

    def python(self, model):
        if self.runtime is not None:
            env = '.venv-transformers' if model == 'qwen17' else '.venv'
            return self.runtime / env / 'Scripts/python.exe'
        executable = Path(sys.executable)
        return executable.with_name('python.exe') if executable.name.lower() == 'pythonw.exe' else executable

    def launch(self, command, output):
        env = {**os.environ, 'PYTHONUTF8': '1', 'PYTHONUNBUFFERED': '1'}
        process = subprocess.Popen([str(arg) for arg in command], cwd=self.repo, env=env,
                                   stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NO_WINDOW,
                                   text=True, encoding='utf-8', errors='replace')
        self.children.append(process)
        return process

    @staticmethod
    def healthy(port):
        connection = HTTPConnection('127.0.0.1', port, timeout=1)
        try:
            connection.request('GET', '/health')
            return connection.getresponse().status == 200
        except OSError:
            return False
        finally:
            connection.close()

    def service(self, name, command, port, seconds, label, log):
        if self.cancel.is_set():
            return None
        item = self.resident.active().get(name)
        if item is None:
            self.post('status', text=f'正在启动{label}…')
            with log.open('w', encoding='utf-8') as output:
                process = self.launch(command, output)
            item = self.resident.add(name, process.pid, port)
            self.children.remove(process)
        port = item['port']
        while not self.cancel.is_set():
            if process_creation(item['pid']) != item['creation']:
                raise RuntimeError(f'{label}启动失败。日志在 {log}')
            if self.healthy(port):
                self.resident.mark_ready(name)
                self.post('resident', models=self.resident.active())
                return port
            elapsed = int(time.monotonic() - item['started'])
            if elapsed >= seconds:
                self.resident.stop(name)
                raise RuntimeError(f'{label}启动超时。日志在 {log}')
            self.post('status', text=f'正在启动{label}… 已等待 {elapsed} 秒')
            self.cancel.wait(1)
        return None

    def run(self, job):
        try:
            self.execute(job)
        except (OSError, ValueError, RuntimeError) as error:
            if not self.cancel.is_set():
                self.post('failed', text=str(error))
        finally:
            for process in reversed(self.children):
                self.stop_process(process)
            self.post('done', cancelled=self.cancel.is_set(), models=self.resident.active())

    @staticmethod
    def stop_process(process):
        if process.poll() is None:
            subprocess.run(['taskkill.exe', '/PID', str(process.pid), '/T', '/F'],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           creationflags=subprocess.CREATE_NO_WINDOW, check=False)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    def execute(self, job):
        if job.action == 'unload':
            for name in ('vllm', 'corrector'):
                self.resident.stop(name)
            self.post('status', text='模型已卸载')
            return
        active = self.resident.active()
        if self.runtime is not None and 'vllm' not in active and self.healthy(18817):
            raise RuntimeError('旧的千问听写窗口仍在运行。请先关闭它，再从这里启动。')
        model = 'qwen17' if job.model == 'vllm' else job.model
        command = [self.python(job.model), '-X', 'utf8', '-m', 'qwen_transcriber',
                   'file' if job.source else 'dictate']
        if job.source:
            command.append(job.source)
        else:
            command.extend(['--key', str(job.key), '--json-events'])
        command.extend(['--model', model])
        logs = Path(os.getenv('LOCALAPPDATA', Path.home())) / 'LocalQwenTranscriber' / 'logs'
        logs.mkdir(parents=True, exist_ok=True)

        if job.model == 'vllm':
            if not self.has_vllm:
                raise RuntimeError('当前环境缺少 Windows vLLM。可以选择整段听写或 Whisper。')
            port = self.service('vllm', [self.python('whisper-turbo'), '-X', 'utf8',
                                        self.runtime / 'vllm-windows-runtime/probe-server.py'],
                                18817, 300, '千问 vLLM', logs / 'vllm.log')
            if port is None:
                return
            command.extend(['--vllm-port', str(port)])
        elif self.runtime is not None:
            if 'vllm' in active:
                self.post('status', text='正在为所选模型腾出显存…')
                self.resident.stop('vllm')
                self.post('resident', models=self.resident.active())
            name = {'qwen17': 'Qwen3-ASR-1.7B-hf-sharded',
                    'whisper-turbo': 'faster-whisper-large-v3-turbo'}[model]
            checkpoint = self.runtime / 'models' / name
            if checkpoint.is_dir():
                command.extend(['--checkpoint', checkpoint])
        if self.cancel.is_set():
            return

        if job.correction:
            if self.has_corrector:
                with socket.socket() as address:
                    address.bind(('127.0.0.1', 0))
                    port = address.getsockname()[1]
                path = self.runtime / 'correction-runtime'
                port = self.service('corrector',
                                    [path / 'llama/llama-server.exe', '-m', path / 'qwen3.5-2b-q4.gguf',
                                     '-c', '2048', '-np', '1', '-b', '128', '-ub', '128', '-ngl', '0',
                                     '-t', '6', '--host', '127.0.0.1', '--port', str(port),
                                     '--reasoning', 'off', '--no-repack'],
                                    port, 35, '本地纠错模型', logs / 'corrector.log')
                if port is None:
                    return
            else:
                port = 8123
                if not self.healthy(port):
                    raise RuntimeError('本地纠错服务尚未启动。请按 README 配置，或取消勾选纠错。')
            command.extend(['--correct', f'--context={job.context}', '--correction-port', str(port)])
        if self.cancel.is_set():
            return
        if job.action == 'preload':
            self.post('status', text='模型已预加载，可以开始听写')
            return

        self.post('status', text='正在加载转写模型…' if job.model != 'vllm' else '正在启动听写…')
        with TemporaryDirectory(prefix='local-qwen-desktop-') as directory:
            report = Path(directory) / 'report.json'
            if job.source:
                command.extend(['--out', report])
            process = self.launch(command, subprocess.PIPE)
            output = SimpleQueue()

            def read_output():
                with process.stdout:
                    for line in process.stdout:
                        output.put(line.strip())

            reader = Thread(target=read_output, daemon=True)
            reader.start()
            tail = deque(maxlen=12)
            while not self.cancel.is_set():
                while not output.empty():
                    line = output.get()
                    if line.startswith('{"event":'):
                        self.events.put(json.loads(line))
                    elif line:
                        tail.append(line)
                if process.poll() is not None and not reader.is_alive() and output.empty():
                    break
                self.cancel.wait(0.06)
            if self.cancel.is_set():
                self.stop_process(process)
                return
            if process.returncode:
                log = logs / 'transcriber.log'
                log.write_text('\n'.join(tail), encoding='utf-8')
                raise RuntimeError(f'转写进程退出。日志在 {log}')
            if job.source:
                result = json.loads(report.read_text(encoding='utf-8'))
                self.post('file_result', report=result)
