"""The source inventory must not silently undercount inputs."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "count_loc.py"


class CountLocTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="silica-build-checkout-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "scripts").mkdir()
        self.script = self.root / "scripts" / SCRIPT.name
        shutil.copyfile(SCRIPT, self.script)
        (self.root / "src" / "rebuild").mkdir(parents=True)
        self.sample = self.root / "src" / "rebuild" / "one.cpp"

    def run_count(self):
        return subprocess.run([sys.executable, self.script], cwd=self.root,
                              capture_output=True, text=True, timeout=10)

    def test_checkout_name_and_preprocessor(self):
        self.sample.write_text("#include <vector>\n// comment\nint n;\n\n")
        (self.root / "src-extra").mkdir()
        (self.root / "src-extra" / "noise.cpp").write_text("int unrelated;\n")
        result = self.run_count()
        self.assertEqual(result.returncode, 0, result.stderr)
        row = next(line for line in result.stdout.splitlines() if line.startswith("C++ Host Sources"))
        self.assertEqual(row.split()[-4:], ["1", "4", "2", "1"])

    def test_invalid_text_fails_without_total(self):
        self.sample.write_bytes(b"bad\xff")
        result = self.run_count()
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("GRAND TOTAL", result.stdout)
        self.assertIn("one.cpp", result.stderr)


if __name__ == "__main__":
    unittest.main()
