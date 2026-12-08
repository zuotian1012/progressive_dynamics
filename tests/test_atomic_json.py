import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from scripts.atomic_json import write_json


class AtomicJsonTest(unittest.TestCase):
    @unittest.skipUnless(os.name=='nt','Windows sharing modes')
    def test_real_windows_reader_temporarily_denies_file_replacement(self):
        import ctypes
        from ctypes import wintypes
        import threading
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.CreateFileW.argtypes=(wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,ctypes.c_void_p,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE)
        kernel.CreateFileW.restype=wintypes.HANDLE
        kernel.CloseHandle.argtypes=(wintypes.HANDLE,)
        kernel.CloseHandle.restype=wintypes.BOOL
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'run.json'
            write_json(p,{'step':1})
            # Allow other readers/writers, but deliberately deny delete/rename.
            handle=kernel.CreateFileW(str(p),0x80000000,3,None,3,0x80,None)
            self.assertNotEqual(handle,ctypes.c_void_p(-1).value)
            unlock=threading.Timer(.25,lambda:kernel.CloseHandle(handle))
            unlock.start()
            try:write_json(p,{'step':2},retry_seconds=3)
            finally:unlock.join()
            self.assertEqual(json.loads(p.read_text()),{'step':2})

    def test_temporary_sharing_conflict_keeps_old_snapshot_then_retries(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'run.json'
            write_json(p,{'step':1})
            replace=Path.replace
            attempts=[]
            def conflict(source,target):
                attempts.append(1)
                self.assertEqual(json.loads(p.read_text()),{'step':1})
                if len(attempts)<3:raise PermissionError('sharing conflict')
                return replace(source,target)
            with patch.object(Path,'replace',conflict):
                write_json(p,{'step':2})
            self.assertEqual(len(attempts),3)
            self.assertEqual(json.loads(p.read_text()),{'step':2})
            self.assertEqual(list(Path(directory).iterdir()),[p])

    def test_permanent_permission_failure_preserves_old_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'run.json'
            write_json(p,{'step':1})
            with patch.object(Path,'replace',side_effect=PermissionError('denied')):
                with self.assertRaises(PermissionError):write_json(p,{'step':2},retry_seconds=0)
            self.assertEqual(json.loads(p.read_text()),{'step':1})
            self.assertEqual(list(Path(directory).iterdir()),[p])

if __name__=='__main__':unittest.main()
