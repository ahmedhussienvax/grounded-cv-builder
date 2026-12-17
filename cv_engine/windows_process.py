"""Windows process fingerprints for cleanup of an explicitly owned Word instance."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from pathlib import Path
import sys


def _kernel_api():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.GetProcessTimes.argtypes = (wintypes.HANDLE, *([ctypes.POINTER(wintypes.FILETIME)] * 4))
    kernel.QueryFullProcessImageNameW.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD))
    kernel.TerminateProcess.argtypes = (wintypes.HANDLE, wintypes.UINT)
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    return kernel


def _handle_identity(kernel, handle, pid: int) -> dict | None:
    times = [wintypes.FILETIME() for _ in range(4)]
    if not kernel.GetProcessTimes(handle, *(ctypes.byref(value) for value in times)):
        return None
    length = wintypes.DWORD(32768)
    buffer = ctypes.create_unicode_buffer(length.value)
    if not kernel.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(length)):
        return None
    created = (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
    return {"pid": pid, "created": created, "executable": buffer.value}


def process_identity(pid: int) -> dict | None:
    if sys.platform != "win32" or type(pid) is not int or pid <= 0:
        return None
    kernel = _kernel_api()
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        return None
    try:
        return _handle_identity(kernel, handle, pid)
    finally:
        kernel.CloseHandle(handle)


def terminate_owned_word(identity: dict) -> None:
    pid = identity.get("pid")
    if sys.platform != "win32" or type(pid) is not int or pid <= 0:
        return
    kernel = _kernel_api()
    handle = kernel.OpenProcess(0x101001, False, pid)
    if not handle:
        return
    try:
        current = _handle_identity(kernel, handle, pid)
        if current != identity or Path(current["executable"]).name.casefold() != "winword.exe":
            return
        kernel.TerminateProcess(handle, 1)
        kernel.WaitForSingleObject(handle, 5000)
    finally:
        kernel.CloseHandle(handle)
