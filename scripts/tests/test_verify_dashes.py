from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / 'verify_dashes.py'


class SourceTraversal(unittest.TestCase):
    def test_build_named_checkout_still_scans_source(self):
        with tempfile.TemporaryDirectory(prefix='silica-build-checkout-') as temporary:
            root = Path(temporary)
            (root / 'scripts').mkdir()
            scan = root / 'scripts' / SCRIPT.name
            shutil.copy(SCRIPT, scan)
            output = root / 'build'
            output.mkdir()
            dash = chr(0x2014)
            (output / 'generated.txt').write_text(dash, encoding='utf-8')
            source = root / 'src' / 'rebuild_support'
            source.mkdir(parents=True)
            sample = source / 'header.h'
            sample.write_text('clean\n', encoding='utf-8')

            def run():
                return subprocess.run(
                    [sys.executable, scan], cwd=root, capture_output=True, text=True,
                )

            clean = run()
            self.assertEqual(clean.returncode, 0, clean.stdout + clean.stderr)
            sample.write_text('// ' + dash + '\n', encoding='utf-8')
            dirty = run()
            self.assertEqual(dirty.returncode, 1, dirty.stdout + dirty.stderr)
            self.assertIn('header.h:1: contains em-dash', dirty.stdout)
            self.assertNotIn('generated.txt', dirty.stdout)


if __name__ == '__main__':
    unittest.main()
