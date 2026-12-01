"""A small Windows preview window that leaves the target application focused."""
import ctypes
from ctypes import wintypes
import tkinter as tk


class Preview:
    def __init__(self, user32):
        self.window = tk.Tk()
        self.window.overrideredirect(True)
        self.window.attributes('-alpha', 0.0)
        self.window.attributes('-topmost', True)
        self.window.geometry('600x88-28-98')
        self.label = tk.Label(self.window, text='', bg='#172a31', fg='white', justify='left',
                              font=('Microsoft YaHei UI', 13), anchor='w', wraplength=560, padx=20)
        self.label.pack(fill='both', expand=True)
        self.window.update_idletasks()
        # Apply styles to Tk's outer window. Keep it mapped and toggle opacity
        # because deiconifying a Tk window on Windows can take keyboard focus.
        user32.GetAncestor.argtypes = (wintypes.HWND, wintypes.UINT)
        user32.GetAncestor.restype = wintypes.HWND
        hwnd = user32.GetAncestor(self.window.winfo_id(), 2)
        user32.GetWindowLongW.argtypes = (wintypes.HWND, ctypes.c_int)
        user32.GetWindowLongW.restype = ctypes.c_long
        user32.SetWindowLongW.argtypes = (wintypes.HWND, ctypes.c_int, ctypes.c_long)
        user32.SetWindowLongW.restype = ctypes.c_long
        if hwnd:
            style = user32.GetWindowLongW(hwnd, -20)
            user32.SetWindowLongW(hwnd, -20, style | 0x080000A0)  # NOACTIVATE, TOOLWINDOW, TRANSPARENT.

    def show(self, text):
        self.label.configure(text=text)
        self.window.attributes('-alpha', 0.96)

    def hide(self):
        self.window.attributes('-alpha', 0.0)
        self.pump()

    def pump(self):
        self.window.update()

    def close(self):
        self.window.destroy()
