import codecs
import gzip
from pathlib import Path
import tempfile
import unittest

from scripts.solver_log import read_solver_log, iter_solver_log


class SolverLogTest(unittest.TestCase):
    def test_preserves_audit_records_across_shell_encodings(self):
        records = 'FLAG_PSQ_EXACT_OFFSET enabled=false\r\nBUNNY_RMS consecutive=3\r\n完成\r\n'
        variants = [records.encode('utf-8'), records.encode('utf-8-sig'),
                    codecs.BOM_UTF16_LE + records.encode('utf-16-le'),
                    codecs.BOM_UTF16_BE + records.encode('utf-16-be'),
                    records.encode('utf-32')]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'L2.log'
            for data in variants:
                with self.subTest(prefix=data[:4]):
                    path.write_bytes(data)
                    self.assertEqual(read_solver_log(path), records.replace('\r\n', '\n'))
                    self.assertEqual(list(iter_solver_log(path)), records.replace('\r\n', '\n').splitlines(keepends=True))
                    self.assertEqual(path.read_bytes(), data)

    def test_rejects_corrupt_log_instead_of_losing_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'L2.log'
            path.write_bytes(b'FLAG_SEARCH_TRIAL \xff')
            with self.assertRaises(UnicodeDecodeError):
                read_solver_log(path)

    def test_mixed_windows_exception_preserves_numerical_records_and_raw_log(self):
        records=b'FLAG_SEARCH_TRIAL frame=2295 converged=true\r\n'
        error='PermissionError: [WinError 5] 拒绝访问。\r\n'.encode('gbk')
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'L1.log.gz'
            with gzip.open(path,'wb') as f:f.write(records+error)
            original=path.read_bytes()
            lines=list(iter_solver_log(path.with_suffix('')))
            self.assertEqual(lines[0],records.decode().replace('\r\n','\n'))
            self.assertIn('PermissionError: [WinError 5]',lines[1])
            self.assertIn('\\x',lines[1])
            self.assertEqual(path.read_bytes(),original)


if __name__ == '__main__':
    unittest.main()
