"""Track model processes across desktop sessions without acting on reused PIDs."""
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import subprocess
import time


def process_creation(pid):
    kernel = ctypes.WinDLL('kernel32')
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    kernel.GetProcessTimes.argtypes = (wintypes.HANDLE,) + (ctypes.POINTER(wintypes.FILETIME),) * 4
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        return None
    try:
        code = wintypes.DWORD()
        times = [wintypes.FILETIME() for _ in range(4)]
        if (not kernel.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value != 259
                or not kernel.GetProcessTimes(handle, *(ctypes.byref(value) for value in times))):
            return None
        birth = times[0]
        return (birth.dwHighDateTime << 32) | birth.dwLowDateTime
    finally:
        kernel.CloseHandle(handle)


class ResidentModels:
    def __init__(self, runtime):
        self.path = runtime / 'desktop-services.json' if runtime is not None else None

    def read(self):
        if self.path is None:
            return {}
        try:
            return json.loads(self.path.read_text(encoding='utf-8'))
        except (FileNotFoundError, ValueError):
            return {}

    def write(self, records):
        temporary = self.path.with_suffix('.tmp')
        temporary.write_text(json.dumps(records), encoding='utf-8')
        temporary.replace(self.path)

    def active(self):
        return {name: item for name, item in self.read().items()
                if process_creation(item['pid']) == item['creation']}

    def add(self, name, pid, port):
        creation = process_creation(pid)
        if creation is None:
            raise RuntimeError('模型进程启动后立即退出。')
        records = self.active()
        records[name] = {'pid': pid, 'creation': creation, 'port': port,
                         'started': time.monotonic(), 'ready': False}
        self.write(records)
        return records[name]

    def mark_ready(self, name):
        records = self.active()
        if name in records and not records[name]['ready']:
            records[name]['ready'] = True
            self.write(records)

    def stop(self, name):
        records = self.active()
        if name not in records:
            return
        item = records[name]
        subprocess.run(['taskkill.exe', '/PID', str(item['pid']), '/T', '/F'],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       creationflags=subprocess.CREATE_NO_WINDOW, check=False)
        deadline = time.monotonic() + 5
        while process_creation(item['pid']) == item['creation']:
            if time.monotonic() >= deadline:
                raise RuntimeError('无法卸载模型进程，请稍后重试。')
            time.sleep(0.05)
        del records[name]
        self.write(records)
