"""Disable Windows console Quick Edit Mode (click-to-pause) for this CMD window."""
from __future__ import annotations

import sys


def disable_quickedit() -> bool:
    if not sys.platform.startswith("win"):
        return False
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        std_input_handle = -10
        enable_quick_edit = 0x0040
        enable_extended_flags = 0x0080

        handle = kernel32.GetStdHandle(std_input_handle)
        mode = ctypes.c_uint()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        mode.value = (mode.value | enable_extended_flags) & ~enable_quick_edit
        return bool(kernel32.SetConsoleMode(handle, mode.value))
    except Exception:
        return False


if __name__ == "__main__":
    disable_quickedit()
