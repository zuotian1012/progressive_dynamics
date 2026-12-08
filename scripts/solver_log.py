"""Read native logs from subprocesses and PowerShell redirection without rewriting them."""
from contextlib import contextmanager
from io import TextIOWrapper
from pathlib import Path
import codecs
import gzip


def _utf8_lines(raw):
    for line in raw:
        try:
            decoded = line.decode('utf-8-sig')
        except UnicodeDecodeError:
            # Historical Python tracebacks used Windows CP936 while the native
            # solver emitted UTF-8. Escape bytes only on OS exception lines;
            # never silently repair corrupted numerical audit records.
            if not line.startswith((b'PermissionError:', b'OSError:', b'FileNotFoundError:')):
                raise
            decoded = line.decode('utf-8-sig', errors='backslashreplace')
        yield decoded.replace('\r\n','\n')


@contextmanager
def open_solver_log(path):
    path=Path(path)
    if not path.exists() and path.with_suffix(path.suffix+'.gz').exists():path=path.with_suffix(path.suffix+'.gz')
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rb') as raw:
        prefix = raw.read(4)
        raw.seek(0)
        if prefix.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
            encoding = 'utf-32'
        elif prefix.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
            encoding = 'utf-16'
        else:
            yield _utf8_lines(raw)
            return
        with TextIOWrapper(raw, encoding=encoding) as text:
            yield text


def read_solver_log(path):
    with open_solver_log(path) as stream:
        return ''.join(stream)


def iter_solver_log(path):
    with open_solver_log(path) as stream:
        yield from stream
