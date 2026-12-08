"""Input integrity checks for native C-IPC hierarchy-level runs."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scripts.cipc_export_bunny import export


class CIPCInputsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.assets = self.root/'assets'
        self.assets.mkdir()
        self.x = np.array([[.12345678901234567, 0., .6], [1., 0., .6], [0., 1., .6]])
        self.f = np.array([[0, 1, 2]], dtype=np.int64)
        for name in ('mesh_0', 'mesh_7', 'bunny'):
            np.savez(self.assets/f'{name}.npz', vertices=self.x, faces=self.f)

    def run_export(self, level):
        with contextlib.redirect_stdout(io.StringIO()):
            return export(self.assets, self.root/'out', level)

    def test_coarse_level_roundtrip_is_lossless(self):
        meta = self.run_export(0)
        rows = (self.root/'out/cloth.obj').read_text().splitlines()
        actual = np.array([[float(v) for v in row.split()[1:]] for row in rows if row.startswith('v ')])
        np.testing.assert_array_equal(actual, self.x)
        self.assertEqual(meta['meshes']['cloth']['source_file'], 'mesh_0.npz')
        self.assertEqual(meta['level'], 0)
        self.assertEqual(meta['method'], 'direct')

    def test_existing_output_is_preserved(self):
        self.run_export(7)
        path = self.root/'out/manifest.json'
        original = path.read_bytes()
        with self.assertRaises(FileExistsError):
            self.run_export(0)
        self.assertEqual(original, path.read_bytes())

    def test_invalid_obstacle_creates_no_partial_bundle(self):
        np.savez(self.assets/'bunny.npz', vertices=self.x, faces=[[0, 1, 9]])
        with self.assertRaises(ValueError):
            self.run_export(0)
        self.assertFalse((self.root/'out').exists())

    def test_degenerate_and_nonfinite_input_rejected(self):
        for x, f in [(self.x, [[0, 0, 2]]), (self.x*np.nan, self.f)]:
            with self.subTest(faces=f):
                np.savez(self.assets/'mesh_0.npz', vertices=x, faces=f)
                with self.assertRaises(ValueError):
                    self.run_export(0)
                self.assertFalse((self.root/'out').exists())


if __name__ == '__main__':
    unittest.main()
