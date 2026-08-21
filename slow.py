import whisper
import numpy as np
import torch
from pydub import AudioSegment
from pathlib import Path
import zhconv

SUPPORTED_AUDIO_EXTENSIONS = {".mp3", ".wav"}


def load_audio(audio_path):
    suffix = Path(audio_path).suffix.lower()

    if suffix == ".mp3":
        return AudioSegment.from_mp3(audio_path)
    if suffix == ".wav":
        return AudioSegment.from_wav(audio_path)

    supported = ", ".join(sorted(SUPPORTED_AUDIO_EXTENSIONS))
    raise ValueError(f"不支持的音频格式: {suffix}，仅支持 {supported}")


def transcribe_audio(audio_path, model, language="zh"):
    """使用 whisper 将音频文件转换为文字"""
    # 使用 pydub 加载音频文件
    audio = load_audio(audio_path)

    # 转换为单声道，16kHz 采样率（Whisper 需要的格式）
    audio = audio.set_frame_rate(16000).set_channels(1)

    # 转换为 numpy 数组，并归一化到 [-1, 1] 范围
    audio_array = np.array(audio.get_array_of_samples(), dtype=np.float32)
    # 归一化：根据采样位深度计算最大值
    max_value = 1 << (8 * audio.sample_width - 1)
    audio_array = audio_array / max_value

    # 转录音频，指定语言为中文
    result = model.transcribe(audio_array, language=language, fp16=True)

    # 获取转录的文字
    text = result["text"]

    # 转换为简体中文
    text = zhconv.convert(text, 'zh-cn')

    return text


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
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA 不可用，请确认已安装 CUDA 版 PyTorch 和兼容的 NVIDIA 驱动"
        )

    device = "cuda:0"
    gpu = torch.cuda.get_device_properties(0)
    gpu_memory_gb = gpu.total_memory / (1024**3)
    print(f"Torch: {torch.__version__}")
    print(f"CUDA: {torch.version.cuda}")
    print(f"GPU: {gpu.name} ({gpu_memory_gb:.1f} GB)")

    # 加载 whisper 模型（只加载一次）
    print("正在使用 CUDA 加载 Whisper 模型...")
    model = whisper.load_model("base", device=device)
    print("模型加载完成\n")

    # 遍历每个文件进行转换
    for idx, audio_file in enumerate(audio_files, 1):
        print(f"[{idx}/{total_files}] 正在处理: {audio_file.name}")

        try:
            # 转换音频
            text = transcribe_audio(str(audio_file), model, language="zh")

            # 生成输出文件名（替换后缀为 .txt）
            txt_filename = audio_file.stem + ".txt"
            txt_path = voicetxt_dir / txt_filename

            # 保存到文件
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(text)

            print(f"  已保存到: {txt_path}\n")

        except Exception as e:
            print(f"  错误: {e}\n")
            continue

    print("所有文件处理完成！")


if __name__ == "__main__":
    main()
