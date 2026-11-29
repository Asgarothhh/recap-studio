from PyQt6.QtWidgets import QApplication
import os
import sys
from importlib.machinery import ModuleSpec
from unittest.mock import MagicMock

from dotenv import load_dotenv

load_dotenv()

# LangSmith только по явному флагу в .env. Иначе трейсинг даёт 403 и засоряет логи.
_tracing = os.getenv("LANGCHAIN_TRACING_V2", "").strip().lower()
if _tracing not in {"true", "1", "yes"}:
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ.pop("LANGCHAIN_ENDPOINT", None)
    # Не отправляем трейсы, даже если ключ задан в окружении Conda/системы.
    os.environ["LANGCHAIN_API_KEY"] = ""

# 1. Жестко привязываемся к вашему рабочему FFmpeg, ставя его в абсолютный приоритет
working_ffmpeg_dir = r"D:\ffmpeg-7.0-full_build\ffmpeg-7.0-full_build\bin"
os.environ["PATH"] = working_ffmpeg_dir + os.path.pathsep + os.environ["PATH"]

# 2. Оставляем кондовские либы ТОЛЬКО для внутренних DLL Python (типа torchcodec)
conda_bin_dir = os.path.join(sys.prefix, "Library", "bin")
if os.path.exists(conda_bin_dir):
    os.add_dll_directory(conda_bin_dir)

# 3. Наш проверенный C++ "паспортный" трюк для обмана torchcodec
torchcodec_mock = MagicMock()
torchcodec_mock.__spec__ = ModuleSpec("torchcodec", None)
sys.modules['torchcodec'] = torchcodec_mock

decoders_mock = MagicMock()
decoders_mock.__spec__ = ModuleSpec("torchcodec.decoders", None)
sys.modules['torchcodec.decoders'] = decoders_mock
from src.app import ProtonApp

def main():
    app = QApplication(sys.argv)
    window = ProtonApp()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
