import pathlib
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
BUILD_PS1 = REPO_ROOT / "build.ps1"


class TestBuildPs1Contract(unittest.TestCase):
    def setUp(self):
        self.text = BUILD_PS1.read_text(encoding="utf-8")

    def test_preserves_existing_flags_and_adds_oneapi_and_preset(self):
        for flag in ("$RunTests", "$RunBench", "$Clean", "$OneApiRoot", "$Preset"):
            self.assertIn(flag, self.text)
        self.assertIn("$env:ONEAPI_ROOT", self.text)
        self.assertIn('= "win-jit"', self.text)

    def test_uses_cmake_and_ctest_presets(self):
        self.assertIn('cmake --preset `"$Preset`"', self.text)
        self.assertIn('cmake --build --preset `"$Preset`"', self.text)
        self.assertIn('ctest --preset `"$Preset`"', self.text)
        self.assertNotIn("test_aurex_mvp.exe", self.text)
        self.assertNotIn("test_tier3_eltwise.exe", self.text)


if __name__ == "__main__":
    unittest.main()
