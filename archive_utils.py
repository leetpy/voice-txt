import shutil
import zipfile
from pathlib import Path, PurePosixPath


WINDOWS_INVALID_CHARS = set('<>:"/\\|?*')
WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{number}" for number in range(1, 10)),
    *(f"LPT{number}" for number in range(1, 10)),
}


def _safe_windows_filename(name):
    if not name or name[-1] in {" ", "."}:
        return False
    if any(char in WINDOWS_INVALID_CHARS or ord(char) < 32 for char in name):
        return False
    return Path(name).stem.upper() not in WINDOWS_RESERVED_NAMES


def extract_audio_files(archive_path, destination, supported_extensions):
    """提取 ZIP 根目录或一层子目录内的音频。"""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    extracted = []
    output_names = set()

    try:
        with zipfile.ZipFile(archive_path) as archive:
            for info in archive.infolist():
                if info.is_dir():
                    continue

                normalized = info.filename.replace("\\", "/")
                path = PurePosixPath(normalized)
                if (
                    any(part.casefold() == "__macosx" for part in path.parts)
                    or path.name.startswith("._")
                ):
                    continue
                if Path(path.name).suffix.lower() not in supported_extensions:
                    continue
                if path.is_absolute() or ".." in path.parts or len(path.parts) > 2:
                    raise ValueError("ZIP 最多只能包含一层文件夹")
                if not _safe_windows_filename(path.name):
                    raise ValueError(f"文件名在 Windows 下无效: {path.name}")

                output_name = f"{Path(path.name).stem}.txt".casefold()
                if output_name in output_names:
                    raise ValueError(f"存在会生成同名 TXT 的音频: {path.name}")
                output_names.add(output_name)

                target = destination / path.name
                with archive.open(info) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
                extracted.append(target)
    except zipfile.BadZipFile as error:
        raise ValueError("上传的文件不是有效的 ZIP") from error

    if not extracted:
        raise ValueError("ZIP 中没有找到 .mp3 或 .wav 文件")
    return extracted


def create_result_zip(txt_files, result_path):
    with zipfile.ZipFile(result_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for txt_file in txt_files:
            archive.write(txt_file, arcname=txt_file.name)
