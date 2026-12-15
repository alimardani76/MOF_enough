"""One startup and one completion verification with Windows read-only leases."""
from contextlib import contextmanager, ExitStack
from pathlib import Path
import os
from core import checksum, read
from errors import IntegrityError

@contextmanager
def deny_mutation(path):
    if os.name!="nt":
        raise IntegrityError("Production input leases require the certified Windows runtime")
    import ctypes
    from ctypes import wintypes
    kernel=ctypes.WinDLL("kernel32",use_last_error=True)
    open_file=kernel.CreateFileW
    open_file.argtypes=(wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,wintypes.LPVOID,
                        wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE)
    open_file.restype=wintypes.HANDLE
    close_file=kernel.CloseHandle
    close_file.argtypes=(wintypes.HANDLE,)
    close_file.restype=wintypes.BOOL
    handle=open_file(str(path),0x80000000,1,None,3,0x80,None)
    if handle==ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        yield
    finally:
        close_file(handle)

def fingerprint(path):
    stat=path.stat()
    return (stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)

class InputGuard:
    def __init__(self,expected,protected):
        self.expected={Path(k).resolve(strict=True):v for k,v in expected.items()}
        self.paths=set(self.expected)|{Path(p).resolve(strict=True) for p in protected}
        self.signatures={p:fingerprint(p) for p in self.paths}
        self.verifications=0

    def check(self,all_paths=False):
        for p in self.paths if all_paths else self.expected:
            if fingerprint(p)!=self.signatures[p]:
                raise IntegrityError(f"Frozen input changed during execution: {p.name}")

    def verify(self):
        self.check(all_paths=True)
        for p,digest in self.expected.items():
            if checksum(p)!=digest:
                raise IntegrityError(f"Frozen SHA-256 mismatch: {p.name}")
        self.check(all_paths=True)
        self.verifications+=1

    @contextmanager
    def hold(self):
        with ExitStack() as stack:
            for p in sorted(self.paths):
                stack.enter_context(deny_mutation(p))
            self.verify()
            yield self
            self.verify()

