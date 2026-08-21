import tempfile
import unittest
import zipfile
from pathlib import Path

from archive_utils import create_result_zip, extract_audio_files


SUPPORTED = {".mp3", ".wav"}


class ArchiveUtilsTest(unittest.TestCase):
    def make_zip(self, root, entries):
        archive_path = root / "voices.zip"
        with zipfile.ZipFile(archive_path, "w") as archive:
            for name, content in entries.items():
                archive.writestr(name, content)
        return archive_path

    def test_accepts_audio_in_one_top_level_folder(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            archive_path = self.make_zip(
                root,
                {"voices/first.mp3": b"audio", "voices/readme.txt": b"ignored"},
            )

            extracted = extract_audio_files(archive_path, root / "audio", SUPPORTED)

            self.assertEqual([path.name for path in extracted], ["first.mp3"])
            self.assertEqual(extracted[0].read_bytes(), b"audio")

    def test_ignores_macos_metadata_files(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            archive_path = self.make_zip(
                root,
                {
                    "voices/first.wav": b"audio",
                    "__MACOSX/._voices": b"metadata",
                    "__MACOSX/voices/._first.wav": b"metadata",
                },
            )

            extracted = extract_audio_files(archive_path, root / "audio", SUPPORTED)

            self.assertEqual([path.name for path in extracted], ["first.wav"])

    def test_rejects_audio_below_one_folder(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            archive_path = self.make_zip(root, {"a/b/first.mp3": b"audio"})

            with self.assertRaisesRegex(ValueError, "最多只能包含一层"):
                extract_audio_files(archive_path, root / "audio", SUPPORTED)

    def test_rejects_duplicate_txt_names(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            archive_path = self.make_zip(
                root, {"first.mp3": b"audio", "first.wav": b"audio"}
            )

            with self.assertRaisesRegex(ValueError, "同名 TXT"):
                extract_audio_files(archive_path, root / "audio", SUPPORTED)

    def test_result_zip_contains_flat_txt_files(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            txt_file = root / "first.txt"
            txt_file.write_text("测试", encoding="utf-8")
            result_path = root / "voicetxt.zip"

            create_result_zip([txt_file], result_path)

            with zipfile.ZipFile(result_path) as archive:
                self.assertEqual(archive.namelist(), ["first.txt"])
                self.assertEqual(archive.read("first.txt").decode("utf-8"), "测试")


if __name__ == "__main__":
    unittest.main()
