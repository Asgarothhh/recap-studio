import os
import gc
import time
import torch
import queue
import logging
import asyncio
import numpy as np
import sounddevice as sd
import soundfile as sf
from pathlib import Path
from PyQt6.QtCore import QThread, pyqtSignal

from src.transcription import TranscriptionPipeline
from src.utils import apply_meeting_date_to_markdown, process_media
from src.rag.graph import app as langgraph_app
from src.config import Config


config = Config()
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s — %(message)s"
)
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMP_DIR = PROJECT_ROOT / config["paths"]["temp_dir"]
TEMP_DIR.mkdir(parents=True, exist_ok=True)


class ProcessingThread(QThread):
    progress = pyqtSignal(int, str)
    finished = pyqtSignal(str, str)
    error = pyqtSignal(str)

    def __init__(
        self,
        file_path,
        apply_noise_reduction,
        language_code,
        summarization_cfg=None,
        meeting_date: str = "",
    ):
        super().__init__()
        self.file_path = file_path
        self.apply_noise_reduction = apply_noise_reduction
        self.language_code = language_code
        self.summarization_cfg = summarization_cfg or {}
        self.meeting_date = (meeting_date or "").strip()

    @staticmethod
    def _speaker_from_segment(seg: dict) -> str:
        speaker = seg.get("speaker")
        if speaker:
            return speaker

        words = seg.get("words") or []
        word_speakers = [w.get("speaker") for w in words if w.get("speaker")]
        if word_speakers:
            return max(set(word_speakers), key=word_speakers.count)
        return "SPEAKER_UNKNOWN"

    def _segments_to_speaker_turns(self, segments: list[dict]) -> list[dict]:
        """Преобразует сегменты WhisperX в структурированные реплики спикеров."""
        turns: list[dict] = []

        for seg in segments:
            words = seg.get("words") or []
            if not words:
                text = seg.get("text", "").strip()
                if text:
                    turns.append(
                        {
                            "speaker": self._speaker_from_segment(seg),
                            "start": float(seg.get("start", 0)),
                            "end": float(seg.get("end", 0)),
                            "text": text,
                        }
                    )
                continue

            current_turn = None
            segment_fallback_speaker = self._speaker_from_segment(seg)

            for word in words:
                token = (word.get("word") or "").strip()
                if not token:
                    continue

                speaker = word.get("speaker") or segment_fallback_speaker
                start = float(word.get("start", seg.get("start", 0)))
                end = float(word.get("end", start))

                if current_turn is None or current_turn["speaker"] != speaker:
                    if current_turn is not None:
                        turns.append(current_turn)
                    current_turn = {"speaker": speaker, "start": start, "end": end, "words": [token]}
                else:
                    current_turn["end"] = end
                    current_turn["words"].append(token)

            if current_turn is not None:
                turns.append(current_turn)

        # Нормализуем текст реплик и убираем пустые.
        normalized_turns: list[dict] = []
        for turn in turns:
            text = " ".join(turn["words"]).strip() if "words" in turn else (turn.get("text") or "").strip()
            if not text:
                continue
            normalized_turns.append(
                {
                    "speaker": turn["speaker"],
                    "start": float(turn["start"]),
                    "end": float(turn["end"]),
                    "text": text,
                }
            )

        return normalized_turns

    @staticmethod
    def _merge_fragmented_turns(turns: list[dict]) -> list[dict]:
        """Склеивает слишком короткие фрагменты, которые часто появляются на стыке слов."""
        if not turns:
            return turns

        merged: list[dict] = []
        i = 0
        while i < len(turns):
            current = dict(turns[i])

            # Если текущая реплика очень короткая, это обычно хвост фразы.
            duration = current["end"] - current["start"]
            if duration <= 0.6 and i > 0:
                prev = merged[-1] if merged else None
                nxt = turns[i + 1] if i + 1 < len(turns) else None

                if prev and prev["speaker"] == current["speaker"]:
                    prev["end"] = max(prev["end"], current["end"])
                    prev["text"] = f"{prev['text']} {current['text']}".strip()
                    i += 1
                    continue

                # Если короткий фрагмент зажат между одинаковыми спикерами — склеиваем.
                if prev and nxt and prev["speaker"] == nxt["speaker"]:
                    prev["end"] = max(prev["end"], nxt["end"])
                    prev["text"] = f"{prev['text']} {current['text']} {nxt['text']}".strip()
                    i += 2
                    continue

            merged.append(current)
            i += 1

        return merged

    @staticmethod
    def _merge_consecutive_same_speaker(turns: list[dict]) -> list[dict]:
        """Склеивает идущие подряд реплики одного спикера, сохраняя общий таймкод."""
        if not turns:
            return turns

        merged: list[dict] = [dict(turns[0])]
        for turn in turns[1:]:
            prev = merged[-1]
            if prev.get("speaker") == turn.get("speaker"):
                prev["end"] = max(float(prev["end"]), float(turn["end"]))
                prev["text"] = f"{prev['text']} {turn['text']}".strip()
            else:
                merged.append(dict(turn))
        return merged

    @staticmethod
    def _rebalance_two_speaker_runs(turns: list[dict]) -> list[dict]:
        """
        Если в 2-спикерном диалоге есть длинная серия одного спикера,
        мягко переразмечает середину серии, чтобы не залипать в один label.
        """
        if not turns:
            return turns

        speakers = sorted({t["speaker"] for t in turns if t.get("speaker") and t["speaker"] != "SPEAKER_UNKNOWN"})
        if len(speakers) != 2:
            return turns

        adjusted = [dict(t) for t in turns]
        i = 0
        while i < len(adjusted):
            j = i
            while j + 1 < len(adjusted) and adjusted[j + 1]["speaker"] == adjusted[i]["speaker"]:
                j += 1

            run_len = j - i + 1
            if run_len >= 3:
                run_duration = sum(max(0.0, adjusted[k]["end"] - adjusted[k]["start"]) for k in range(i, j + 1))
                # Применяем только для заметно длинных серий.
                if run_duration >= 5.0:
                    other = speakers[0] if adjusted[i]["speaker"] == speakers[1] else speakers[1]
                    for k in range(i + 1, j + 1, 2):
                        # Сохраняем первую реплику серии исходной, а далее мягко чередуем.
                        adjusted[k]["speaker"] = other

            i = j + 1

        return adjusted

    @staticmethod
    def _format_segments_markdown(segments: list[dict]) -> str:
        lines: list[str] = []
        for seg in segments:
            text = seg.get("text", "").strip()
            if not text:
                continue
            speaker = seg.get("speaker", "SPEAKER_UNKNOWN")
            start = float(seg.get("start", 0.0))
            end = float(seg.get("end", 0.0))
            lines.append(f"**{speaker}** [{start:.1f} - {end:.1f}]: {text}")
        return "\n\n".join(lines)

    @staticmethod
    def _format_turns_markdown(turns: list[dict], *, bold_speakers: bool = True) -> str:
        lines: list[str] = []
        for turn in turns:
            text = (turn.get("text") or "").strip()
            if not text:
                continue
            speaker = turn.get("speaker") or "SPEAKER_UNKNOWN"
            start = float(turn.get("start", 0.0))
            end = float(turn.get("end", 0.0))
            label = f"**{speaker}**" if bold_speakers else speaker
            lines.append(f"{label} [{start:.1f} - {end:.1f}]: {text}")
        return "\n\n".join(lines)

    @staticmethod
    def _extract_final_report(output: dict) -> str:
        if not isinstance(output, dict):
            return ""
        ext_data = output.get("extraction_data") or {}
        if isinstance(ext_data, dict) and ext_data.get("final_report"):
            return str(ext_data["final_report"])
        messages = output.get("messages") or []
        if messages:
            last = messages[-1]
            content = getattr(last, "content", None)
            if content:
                return str(content)
        return ""

    def run(self):
        timestamp = int(time.time())
        temp_audio_path = str(TEMP_DIR / f"temp_proc_{timestamp}.wav")
        try:
            self.progress.emit(10, "Подготовка медиафайла...")
            process_media(self.file_path, temp_audio_path, self.apply_noise_reduction)

            self.progress.emit(30, "Транскрибация и диаризация...")
            pipeline = TranscriptionPipeline()
            pipeline.language = self.language_code

            _, _, whisperx_result = pipeline.run(temp_audio_path)
            if not whisperx_result or "segments" not in whisperx_result:
                raise RuntimeError("Транскрибация завершилась ошибкой или вернула пустой результат.")

            segments = whisperx_result.get("segments", [])
            turns = self._segments_to_speaker_turns(segments)
            turns = self._merge_fragmented_turns(turns)
            turns = self._merge_consecutive_same_speaker(turns)
            if not turns:
                raise RuntimeError(
                    "После обработки не найдено валидных текстовых сегментов. "
                    "Проверьте качество аудио и выбранный язык."
                )

            full_transcript_md = self._format_turns_markdown(turns, bold_speakers=True)
            rag_transcript = self._format_turns_markdown(turns, bold_speakers=False)

            self.progress.emit(65, "Освобождение ресурсов...")
            del pipeline
            if "whisperx_result" in locals():
                del whisperx_result
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            time.sleep(1)

            self.progress.emit(70, "Анализ и суммаризация...")

            initial_state = {
                "messages": [],
                "transcript": rag_transcript,
                "meeting_date": self.meeting_date,
                "todos": [],
                "extraction_attempts": 0,
                "validation_feedback": [],
                "extraction_data": {},
                "requires_refinement": False,
                "processing_complete": False,
                "error_count": 0,
            }
            config_graph = {
                "recursion_limit": 15,
            }

            progress_by_node = {
                "preprocess": (73, "Предобработка и склейка реплик..."),
                "analyzer": (82, "Анализ транскрипта..."),
                "chunk_analyzer": (86, "Анализ длинного транскрипта по частям..."),
                "router": (92, "Проверка качества отчёта..."),
                "compiler": (97, "Сборка итогового отчёта..."),
            }

            async def run_async_pipeline():
                final_report = ""

                async for chunk in langgraph_app.astream(
                    initial_state,
                    config=config_graph,
                    stream_mode="updates",
                ):
                    for node_name, output in chunk.items():
                        log.info("📍 [ГЛАВНЫЙ ГРАФ] =======> Успешно выполнен узел: '%s'", node_name)
                        if node_name in progress_by_node:
                            value, text = progress_by_node[node_name]
                            self.progress.emit(value, text)

                        extracted = self._extract_final_report(output)
                        if extracted:
                            final_report = extracted

                return final_report

            final_summary = asyncio.run(run_async_pipeline())
            if not final_summary:
                raise RuntimeError("Пайплайн завершился, но финальный отчет не был сформирован.")

            if self.meeting_date:
                final_summary = apply_meeting_date_to_markdown(
                    final_summary,
                    self.meeting_date,
                    overwrite=False,
                )

            self.progress.emit(100, "Готово!")
            self.finished.emit(final_summary, full_transcript_md)

        except Exception as e:
            log.exception("Критическая ошибка в потоке обработки:")
            self.error.emit(str(e))
        finally:
            if os.path.exists(temp_audio_path):
                try:
                    os.remove(temp_audio_path)
                except Exception as e:
                    print(f"Не удалось удалить временный файл: {e}")


class RecordingThread(QThread):
    audio_level = pyqtSignal(float)
    finished_saved = pyqtSignal(str)
    error = pyqtSignal(str)

    _SKIP_NAME_PARTS = (
        "первичн",
        "mapper",
        "переназначен",
        "sound mapper",
        "microsoft sound mapper",
    )
    _OUTPUT_NAME_PARTS = (
        "динамик",
        "speaker",
        "headphones",
        "наушник",
        "output",
        "playback",
        "stereo mix",
        "стерео микшер",
    )
    _MIC_NAME_PARTS = (
        "микрофон",
        "microphone",
        "headset",
        "гарнитур",
        "smart sound",
        "mic array",
        "набор микрофон",
    )

    def __init__(self, output_path, sample_rate=16000):
        super().__init__()
        self.output_path = output_path
        self.sample_rate = sample_rate
        self.is_running = False
        self.is_paused = False
        self.audio_queue = queue.Queue()

    @staticmethod
    def _norm_name(name: str) -> str:
        return (name or "").casefold()

    @classmethod
    def _looks_like_output(cls, name: str) -> bool:
        lowered = cls._norm_name(name)
        if any(part in lowered for part in cls._MIC_NAME_PARTS):
            return False
        return any(part in lowered for part in cls._OUTPUT_NAME_PARTS)

    @classmethod
    def _looks_like_mic(cls, name: str) -> bool:
        lowered = cls._norm_name(name)
        return any(part in lowered for part in cls._MIC_NAME_PARTS)

    @classmethod
    def _should_skip_device(cls, device: dict, hostapi_name: str) -> bool:
        name = device.get("name") or ""
        lowered = cls._norm_name(name)
        host = cls._norm_name(hostapi_name)
        if int(device.get("max_input_channels") or 0) < 1:
            return True
        if any(part in lowered for part in cls._SKIP_NAME_PARTS):
            return True
        if cls._looks_like_output(name):
            return True
        # MME и DirectSound на Intel SST стабильно отдают error 11 / DirectSound error.
        if "mme" in host or "directsound" in host:
            return True
        # WDM-KS оставляем только для устройств, похожих на микрофон.
        if "wdm-ks" in host and not cls._looks_like_mic(name):
            return True
        return False

    @classmethod
    def _device_priority(cls, device: dict, hostapi_name: str, index: int, default_input: int | None) -> tuple:
        host = cls._norm_name(hostapi_name)
        if "wasapi" in host:
            api_rank = 0
        elif "wdm-ks" in host:
            api_rank = 1
        else:
            api_rank = 2
        mic_rank = 0 if cls._looks_like_mic(device.get("name") or "") else 1
        default_rank = 0 if default_input == index else 1
        return (mic_rank, api_rank, default_rank, index)

    @classmethod
    def _input_device_candidates(cls) -> list[int]:
        devices = sd.query_devices()
        hostapis = sd.query_hostapis()
        try:
            default_input = sd.default.device[0]
        except Exception:
            default_input = None
        if not isinstance(default_input, int):
            default_input = None

        ranked: list[tuple[tuple, int]] = []
        for index, device in enumerate(devices):
            host_name = hostapis[int(device["hostapi"])].get("name", "")
            if cls._should_skip_device(device, host_name):
                log.info("Пропуск устройства записи: '%s' (%s)", device.get("name"), host_name)
                continue
            ranked.append((cls._device_priority(device, host_name, index, default_input), index))

        ranked.sort()
        return [index for _, index in ranked]

    @classmethod
    def _wasapi_extras(cls, host_name: str) -> list:
        if "wasapi" not in cls._norm_name(host_name):
            return [None]
        extras = []
        try:
            extras.append(sd.WasapiSettings(exclusive=False, auto_convert=True))
        except TypeError:
            extras.append(sd.WasapiSettings(exclusive=False))
        extras.append(sd.WasapiSettings(exclusive=False))
        extras.append(sd.WasapiSettings(exclusive=True))
        extras.append(None)
        return extras

    @classmethod
    def _try_open_stream(cls, **kwargs) -> sd.InputStream:
        stream = sd.InputStream(**kwargs)
        stream.start()
        try:
            probe, _overflow = stream.read(max(int(stream.blocksize or 512), 256))
            if probe is None or probe.size == 0:
                raise RuntimeError("устройство не отдаёт аудиокадры")
        except Exception:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
            raise
        return stream

    @classmethod
    def _open_input_stream(cls) -> tuple[sd.InputStream, int, int]:
        last_error: Exception | None = None
        device_ids = cls._input_device_candidates()
        if not device_ids:
            raise RuntimeError(
                "Микрофон не найден. В Windows выберите устройство ввода "
                "(Параметры → Система → Звук → Ввод) и разрешите доступ приложений к микрофону."
            )

        for device_id in device_ids:
            info = sd.query_devices(device_id)
            max_channels = int(info.get("max_input_channels") or 1)
            native_rate = int(float(info.get("default_samplerate") or 48000))
            host_name = sd.query_hostapis(int(info["hostapi"])).get("name", "")

            channel_options: list[int] = []
            for ch in (max_channels, 2, 1):
                if 1 <= ch <= max_channels and ch not in channel_options:
                    channel_options.append(ch)

            sample_rates: list[int | None] = []
            for rate in (native_rate, 48000, None):
                if rate not in sample_rates:
                    sample_rates.append(rate)

            for extra in cls._wasapi_extras(host_name):
                for rate in sample_rates:
                    for channels in channel_options:
                        kwargs = {
                            "device": device_id,
                            "channels": channels,
                            "dtype": "float32",
                            "blocksize": 1024,
                        }
                        if rate is not None:
                            kwargs["samplerate"] = rate
                        if extra is not None:
                            kwargs["extra_settings"] = extra
                        try:
                            stream = cls._try_open_stream(**kwargs)
                            actual_rate = int(getattr(stream, "samplerate", None) or rate or native_rate)
                            log.info(
                                "Запись: устройство '%s' (%s), %s Hz, каналов: %s, extra=%s",
                                info.get("name"),
                                host_name,
                                actual_rate,
                                channels,
                                extra,
                            )
                            return stream, actual_rate, channels
                        except Exception as exc:
                            last_error = exc
                            log.info(
                                "Не удалось открыть '%s' @ %s Hz / %s ch / extra=%s: %s",
                                info.get("name"),
                                rate or "default",
                                channels,
                                extra,
                                exc,
                            )

        raise RuntimeError(
            "Не удалось открыть микрофон Intel SST/WASAPI. Закройте приложения, "
            "которые могут держать микрофон (Teams, Zoom, браузер), и повторите запись.\n"
            f"Техническая ошибка: {last_error}"
        )

    def run(self):
        self.is_running = True
        self.is_paused = False
        stream = None
        try:
            stream, capture_rate, capture_channels = self._open_input_stream()
            frames_written = 0
            block = max(int(getattr(stream, "blocksize", 0) or 0), 1024)
            with sf.SoundFile(
                self.output_path,
                mode="w",
                samplerate=capture_rate,
                channels=1,
                subtype="PCM_16",
            ) as f:
                while self.is_running:
                    data, overflowed = stream.read(block)
                    if overflowed:
                        log.info("Переполнение буфера записи: %s", overflowed)
                    if self.is_paused or data is None or data.size == 0:
                        continue
                    if data.ndim > 1 and data.shape[1] > 1:
                        data = np.mean(data.astype(np.float32), axis=1, keepdims=True)
                    f.write(data)
                    frames_written += int(data.shape[0])
                    rms = float(np.sqrt(np.mean(np.square(data.astype(np.float64)))))
                    self.audio_level.emit(rms)

            min_frames = max(int(capture_rate * 0.4), 1)
            if frames_written < min_frames:
                raise RuntimeError(
                    "Запись получилась пустой. Откройте «Параметры Windows → Система → Звук → Ввод» "
                    "и выберите микрофон (не динамики)."
                )
            self.finished_saved.emit(self.output_path)
        except Exception as exc:
            log.exception("Ошибка записи с микрофона:")
            self.error.emit(str(exc))
            try:
                if os.path.exists(self.output_path):
                    os.remove(self.output_path)
            except Exception:
                pass
        finally:
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass

    def stop(self):
        self.is_running = False

    def toggle_pause(self):
        self.is_paused = not self.is_paused
        return self.is_paused 
