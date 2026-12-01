"""Run the existing ASR commands and local model services for the desktop app."""
from collections import deque
from dataclasses import dataclass
from http.client import HTTPConnection
import json
import os
from pathlib import Path
from queue import SimpleQueue
import re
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
    sources: tuple[Path, ...] = ()

    @property
    def asr(self):
        return 'whisper' if self.model == 'whisper-turbo' else 'vllm'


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
        return (self.runtime is not None
                and (self.runtime / 'vllm-windows-runtime/.venv/Scripts/vllm.exe').is_file())

    @property
    def has_corrector(self):
        return self.runtime is not None and all((self.runtime / 'correction-runtime' / file).is_file()
                                                for file in ('llama-cuda/llama-server.exe', 'qwen3.5-2b-q4.gguf'))

    def corrector_command(self, port):
        path = self.runtime / 'correction-runtime'
        return [path / 'llama-cuda/llama-server.exe', '-m', path / 'qwen3.5-2b-q4.gguf',
                '-c', '1536', '-np', '1', '-b', '128', '-ub', '128',
                '--cache-ram', '0', '-ngl', 'all',
                '--device', 'CUDA0', '--fit', 'off', '--override-tensor', 'token_embd.weight=CUDA0',
                '-t', '4', '--host', '127.0.0.1', '--port', str(port), '--reasoning', 'off', '--no-repack',
                '-lv', '4']

    def vllm_command(self, port):
        executable = self.runtime / 'vllm-windows-runtime/.venv/Scripts/vllm.exe'
        checkpoint = self.runtime / 'models/Qwen3-ASR-1.7B-vllm'
        model = checkpoint if checkpoint.is_dir() else 'Qwen/Qwen3-ASR-1.7B'
        return [executable, 'serve', model, '--host', '127.0.0.1', '--port', str(port),
                '--served-model-name', 'qwen17',
                '--hf-overrides', '{"architectures":["Qwen3ASRRealtimeGeneration"]}',
                '--dtype', 'bfloat16', '--max-model-len', '1024', '--max-num-seqs', '1',
                '--max-num-batched-tokens', '1024', '--gpu-memory-utilization', '0.66',
                '--kv-cache-memory-bytes', '167772160', '--cpu-offload-gb', '0',
                '--enforce-eager', '--attention-backend', 'TRITON_ATTN',
                '--mm-encoder-attn-backend', 'TORCH_SDPA', '--skip-mm-profiling']

    @staticmethod
    def free_port():
        with socket.socket() as address:
            address.bind(('127.0.0.1', 0))
            return address.getsockname()[1]

    def post(self, event, **details):
        self.events.put({'event': event, **details})

    def python(self):
        if self.runtime is not None:
            return self.runtime / '.venv/Scripts/python.exe'
        executable = Path(sys.executable)
        return executable.with_name('python.exe') if executable.name.lower() == 'pythonw.exe' else executable

    def launch(self, command, output, *, environment=None):
        env = {**os.environ, 'PYTHONUTF8': '1', 'PYTHONUNBUFFERED': '1', **(environment or {})}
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

    def service(self, name, command, port, seconds, label, log, *, environment=None):
        if self.cancel.is_set():
            return None
        item = self.resident.active().get(name)
        if item is None:
            self.post('status', text=f'正在启动{label}…')
            with log.open('w', encoding='utf-8') as output:
                process = self.launch(command, output, environment=environment)
            item = self.resident.add(name, process.pid, port)
            self.children.remove(process)
        port = item['port']
        while not self.cancel.is_set():
            if process_creation(item['pid']) != item['creation']:
                raise RuntimeError(f'{label}启动失败。日志在 {log}')
            if self.healthy(port):
                if name == 'corrector':
                    with log.open(encoding='utf-8', errors='replace') as output:
                        startup = output.read(65536)
                    layers = re.search(r'offloaded (\d+)/(\d+) layers to GPU', startup)
                    if not layers or layers[1] != layers[2] or 'CUDA0 model buffer size' not in startup:
                        raise RuntimeError('纠错模型未确认全部加载到 CUDA0。请卸载模型后重新加载。')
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
            for name in ('vllm', 'whisper', 'corrector'):
                self.resident.stop(name)
            self.post('status', text='模型已卸载')
            return
        active = self.resident.active()
        if any(name != job.asr for name in active.keys() & {'vllm', 'whisper'}):
            raise RuntimeError('已有另一个转写模型常驻显存。请先点「卸载模型」，再启动所选模型。')
        if self.runtime is not None and 'vllm' not in active and self.healthy(18817):
            raise RuntimeError('旧的千问听写窗口仍在运行。请先关闭它，再从这里启动。')
        if job.correction and not self.has_corrector:
            raise RuntimeError('未找到 CUDA 版纠错服务。请安装 GPU 运行库后再启用纠错。')
        sources = job.sources or ((job.source,) if job.source is not None else ())
        model = 'qwen17' if job.model == 'vllm' else job.model
        command = [self.python(), '-X', 'utf8', '-m', 'qwen_transcriber',
                   'file' if sources else 'dictate']
        if not sources:
            command.extend(['--key', str(job.key), '--json-events'])
        command.extend(['--model', model])
        logs = Path(os.getenv('LOCALAPPDATA', Path.home())) / 'LocalQwenTranscriber' / 'logs'
        logs.mkdir(parents=True, exist_ok=True)

        if self.runtime is not None and job.asr == 'vllm':
            if not self.has_vllm:
                raise RuntimeError('当前环境缺少 Windows vLLM。可以选择 Whisper。')
            port = self.service('vllm', self.vllm_command(18817), 18817, 300, '千问 vLLM', logs / 'vllm.log',
                                environment={'VLLM_WORKER_MULTIPROC_METHOD': 'spawn',
                                             'VLLM_USE_FLASHINFER_SAMPLER': '0', 'VLLM_NO_USAGE_STATS': '1'})
            if port is None:
                return
            flag = '--vllm-port' if job.model == 'vllm' and not sources else '--asr-port'
            command.extend([flag, str(port)])
        elif self.runtime is not None:
            port = self.free_port()
            launch = [self.python(), '-X', 'utf8', '-m',
                      'qwen_transcriber.asr_service', '--port', str(port)]
            checkpoint = self.runtime / 'models' / 'faster-whisper-large-v3-turbo'
            if checkpoint.is_dir():
                launch.extend(['--checkpoint', checkpoint])
            port = self.service('whisper', launch, port, 300, 'Whisper Turbo', logs / 'whisper.log')
            if port is None:
                return
            command.extend(['--asr-port', str(port)])
        if self.cancel.is_set():
            return

        if job.correction:
            port = self.free_port()
            port = self.service('corrector', self.corrector_command(port),
                                port, 60, 'GPU 纠错模型', logs / 'corrector.log')
            if port is None:
                return
            command.extend(['--correct', f'--context={job.context}', '--correction-port', str(port)])
        if self.cancel.is_set():
            return
        if job.action == 'preload':
            self.post('status', text='模型已预加载，可以转写文件或听写')
            return

        if not sources:
            self.post('status', text='正在启动听写…')
            self.run_process(command, logs / 'transcriber.log')
            return
        self.transcribe_files(command, sources, logs)

    def transcribe_files(self, command, sources, logs):
        with TemporaryDirectory(prefix='local-qwen-desktop-') as directory:
            for index, source in enumerate(sources):
                if self.cancel.is_set():
                    break
                self.post('file_started', index=index)
                report = Path(directory) / f'{index}.json'
                worker = [*command, '--out', report, '--', source]
                try:
                    self.run_process(worker, logs / f'transcriber-{index + 1}.log')
                    if not self.cancel.is_set():
                        result = json.loads(report.read_text(encoding='utf-8'))
                        self.post('file_result', index=index, report=result)
                except (OSError, ValueError, RuntimeError) as error:
                    if not self.cancel.is_set():
                        self.post('file_failed', index=index, text=str(error))

    def run_process(self, command, log):
        process = self.launch(command, subprocess.PIPE)
        try:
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
                return
            if process.returncode:
                log.write_text('\n'.join(tail), encoding='utf-8')
                raise RuntimeError(f'转写进程退出。日志在 {log}')
        finally:
            self.stop_process(process)
            self.children.remove(process)
