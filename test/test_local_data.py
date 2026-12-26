"""Offline tests. The standalone checker has no model package dependencies."""
import csv
from pathlib import Path
import runpy
import tempfile
import unittest

import numpy as np
import soundfile as sf

root = Path(__file__).resolve().parents[1]
api = runpy.run_path(str(root / "speechmix/module/local_data.py"))
read_pairs, split_pairs = api['read_pairs'], api['split_pairs']


class TestLocalData(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.csv = Path(tmp.name) / "pairs.csv"

    def write(self, rows):
        with self.csv.open('w', encoding='utf-8-sig', newline='') as out:
            csv.writer(out).writerows([['path', 'text']] + rows)

    def test_preview_identifies_exclusions_and_zero_mixdown(self):
        import contextlib
        import io

        x = np.full(16000, .25)
        sf.write(self.csv.parent / "靜.wav", np.stack([x, -x], axis=1), 8000)
        sf.write(self.csv.parent / "短.wav", x[:8000], 8000)
        self.write([["靜.wav", "check"], ["短.wav", "short"]])
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rows, excluded = read_pairs(self.csv, decode=True)
        self.assertEqual((len(rows), excluded), (1, 1))
        self.assertIn("pairs.csv:2: 靜.wav: silent recording", err.getvalue())
        self.assertIn("pairs.csv:3: 短.wav: excluded 1.0000s", err.getvalue())

    def test_examples(self):
        rows, excluded = read_pairs(root / 'example/pairs.csv', decode=True)
        self.assertEqual((len(rows), excluded), (2, 0))
        a, b = split_pairs(rows)
        self.assertNotEqual(a[0]['path'], b[0]['path'])

    def test_downmix_and_filter(self):
        for seconds in (1, 2, 3):
            data = np.zeros((seconds * 8000, 2))
            data[:, 0] = .25
            sf.write(self.csv.parent / f"聲音,{seconds}.wav", data, 8000)
        self.write([[f"聲音,{i}.wav", "複句,\n例子"] for i in (1, 2, 3)])
        rows, excluded = read_pairs(self.csv, 3)
        self.assertEqual(excluded, 2)
        self.assertEqual(rows[0]["text"], "複句,\n例子")
        samples = api["load_audio"](rows[0]["path"])
        self.assertEqual(samples.shape, (32000,))
        self.assertAlmostEqual(float(samples.mean()), .125, places=4)
        with self.assertRaisesRegex(ValueError, "two distinct"):
            split_pairs(rows)

    def test_repeat_paths_and_reordered_input(self):
        rows = [{"path": str(i)} for i in range(40)] * 2
        train, test = split_pairs(rows)
        self.assertEqual((len(train), len(test)), (72, 8))
        paths = lambda items: {item['path'] for item in items}
        self.assertFalse(paths(train) & paths(test))
        self.assertEqual(paths(test), paths(split_pairs(rows[::-1])[1]))

    def test_bad_rows(self):
        for row, message in [(["missing.wav", "x"], "file not found"), (["a", " "], "nonblank"),
                             (["a", "b", "c"], "quote embedded")]:
            self.write([row])
            with self.assertRaisesRegex(ValueError, ":2: .*" + message):
                read_pairs(self.csv)
        self.csv.write_text("audio,transcript\nx,y\n")
        with self.assertRaisesRegex(ValueError, "path,text"):
            read_pairs(self.csv)

    def test_corrupt_audio(self):
        (self.csv.parent / "empty.flac").touch()
        self.write([["empty.flac", "x"]])
        with self.assertRaisesRegex(ValueError, ":2: cannot decode"):
            read_pairs(self.csv)
