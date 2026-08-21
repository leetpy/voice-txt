import time
from pathlib import Path

import ctranslate2
import zhconv
from faster_whisper import BatchedInferencePipeline, WhisperModel

SUPPORTED_AUDIO_EXTENSIONS = {".mp3", ".wav"}


def transcribe_audio(audio_path, model, language="zh"):
    """使用 faster-whisper 将音频文件转换为文字。"""
    started_at = time.perf_counter()
    segments, info = model.transcribe(
        audio_path,
        language=language,
        beam_size=1,
        vad_filter=True,
        batch_size=8,
    )

    # segments 是生成器，迭代时才会真正执行转录
    text = "".join(segment.text for segment in segments)
    elapsed = time.perf_counter() - started_at

    return zhconv.convert(text, "zh-cn"), info.duration, elapsed


def main():
    # 设置目录路径
    voice_dir = Path("voices")
    voicetxt_dir = Path("voicetxt")

    # 确保输出目录存在
    voicetxt_dir.mkdir(parents=True, exist_ok=True)

    # 获取所有支持的音频文件
    audio_files = []
    if voice_dir.exists():
        audio_files = sorted(
            file
            for file in voice_dir.iterdir()
            if file.is_file() and file.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS
        )
    total_files = len(audio_files)

    if total_files == 0:
        print(f"在 {voice_dir} 目录下没有找到 .mp3 或 .wav 文件")
        return

    print(f"找到 {total_files} 个音频文件，开始转换...")

    # 本程序要求使用 NVIDIA GPU，避免静默回退到 CPU
    try:
        gpu_count = ctranslate2.get_cuda_device_count()
    except RuntimeError as error:
        raise RuntimeError(
            "CTranslate2 无法加载 CUDA，请检查 CUDA 12 cuBLAS/cuDNN DLL 和 PATH"
        ) from error

    if gpu_count == 0:
        raise RuntimeError("CTranslate2 未检测到 NVIDIA GPU")

    print(f"CTranslate2: {ctranslate2.__version__}")
    print(f"CUDA GPU 数量: {gpu_count}")
    print("计算精度: float16")

    # 加载 faster-whisper 模型（只加载一次）
    print("正在使用 CUDA 加载 faster-whisper 模型...")
    try:
        whisper_model = WhisperModel("base", device="cuda", compute_type="float16")
    except RuntimeError as error:
        raise RuntimeError(
            "faster-whisper GPU 模型加载失败，请检查 CUDA 12 DLL 和显存"
        ) from error

    model = BatchedInferencePipeline(model=whisper_model)
    print("模型加载完成\n")

    # 遍历每个文件进行转换
    for idx, audio_file in enumerate(audio_files, 1):
        print(f"[{idx}/{total_files}] 正在处理: {audio_file.name}")

        try:
            # 转换音频
            text, audio_duration, elapsed = transcribe_audio(
                str(audio_file), model, language="zh"
            )

            # 生成输出文件名（替换后缀为 .txt）
            txt_filename = audio_file.stem + ".txt"
            txt_path = voicetxt_dir / txt_filename

            # 保存到文件
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(text)

            realtime_speed = audio_duration / elapsed if elapsed > 0 else 0
            print(
                f"  音频时长: {audio_duration:.1f} 秒，"
                f"转录耗时: {elapsed:.1f} 秒，"
                f"速度: {realtime_speed:.1f}x 实时"
            )
            print(f"  已保存到: {txt_path}\n")

        except Exception as e:
            print(f"  错误: {e}\n")
            continue

    print("所有文件处理完成！")


if __name__ == "__main__":
    main()
