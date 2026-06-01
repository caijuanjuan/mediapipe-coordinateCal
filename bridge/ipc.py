"""
Cross-platform IPC primitives: named shared memory + named semaphore.

Linux / macOS : POSIX (posix_ipc + mmap, sem_open).      pip install posix-ipc
Windows       : Win32 via stdlib only — mmap(tagname=...) for the shared
                memory (paging-file backed) and ctypes→kernel32 semaphores.
                No third-party package required on Windows.

The C++ client mirrors these with the matching native APIs (see
cpp/hand_client.cpp). Object names come from bridge/protocol.py, which already
picks POSIX ('/name') vs Windows ('name') spelling per platform.
"""

import mmap
import os

_POSIX = os.name == "posix"

if _POSIX:
    import posix_ipc
else:
    import ctypes
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.CreateSemaphoreW.restype = wintypes.HANDLE
    _k32.CreateSemaphoreW.argtypes = [wintypes.LPVOID, wintypes.LONG,
                                      wintypes.LONG, wintypes.LPCWSTR]
    _k32.OpenSemaphoreW.restype = wintypes.HANDLE
    _k32.OpenSemaphoreW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    _k32.WaitForSingleObject.restype = wintypes.DWORD
    _k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    _k32.ReleaseSemaphore.restype = wintypes.BOOL
    _k32.ReleaseSemaphore.argtypes = [wintypes.HANDLE, wintypes.LONG,
                                      ctypes.POINTER(wintypes.LONG)]
    _k32.CloseHandle.argtypes = [wintypes.HANDLE]

    _SEMAPHORE_ALL_ACCESS = 0x1F0003
    _INFINITE = 0xFFFFFFFF


# ── Module-level unlink helpers (POSIX objects persist until unlinked; on
#    Windows kernel objects auto-free when the last handle closes — no-op). ──
def unlink_shm(name: str) -> None:
    if _POSIX:
        try:
            posix_ipc.unlink_shared_memory(name)
        except posix_ipc.ExistentialError:
            pass


def unlink_sem(name: str) -> None:
    if _POSIX:
        try:
            posix_ipc.unlink_semaphore(name)
        except posix_ipc.ExistentialError:
            pass


class SharedMem:
    """A named shared-memory region. `.buf` is a writable mmap (buffer protocol)."""

    def __init__(self, name: str, size: int, create: bool):
        self._name = name
        if _POSIX:
            flags = posix_ipc.O_CREAT if create else 0
            shm = posix_ipc.SharedMemory(name, flags, size=size)
            self.buf = mmap.mmap(shm.fd, size)
            shm.close_fd()
        else:
            # Named mapping backed by the system paging file. The first caller
            # (the service) creates it; later callers attach by the same tagname.
            self.buf = mmap.mmap(-1, size, tagname=name, access=mmap.ACCESS_WRITE)

    def close(self) -> None:
        try:
            self.buf.close()
        except Exception:
            pass

    def unlink(self) -> None:
        unlink_shm(self._name)


class NamedSemaphore:
    """A counting named semaphore compatible with the C++ client's native one."""

    def __init__(self, name: str, create: bool, initial: int = 0):
        self._name = name
        if _POSIX:
            if create:
                self._sem = posix_ipc.Semaphore(
                    name, posix_ipc.O_CREAT, initial_value=initial)
            else:
                self._sem = posix_ipc.Semaphore(name)
        else:
            if create:
                h = _k32.CreateSemaphoreW(None, initial, 0x7FFFFFFF, name)
            else:
                h = _k32.OpenSemaphoreW(_SEMAPHORE_ALL_ACCESS, False, name)
            if not h:
                raise OSError(ctypes.get_last_error(),
                              f"semaphore {'create' if create else 'open'} failed: {name}")
            self._h = h

    def acquire(self) -> None:
        if _POSIX:
            self._sem.acquire()
        else:
            _k32.WaitForSingleObject(self._h, _INFINITE)

    def release(self) -> None:
        if _POSIX:
            self._sem.release()
        else:
            _k32.ReleaseSemaphore(self._h, 1, None)

    def close(self) -> None:
        if _POSIX:
            try:
                self._sem.close()
            except Exception:
                pass
        else:
            _k32.CloseHandle(self._h)

    def unlink(self) -> None:
        unlink_sem(self._name)
