import os
import sys
from pathlib import Path

# =====================================================================
# ЖЕЛЕЗОБЕТОННЫЙ ХАК ДЛЯ ИСПРАВЛЕНИЯ ОШИБКИ ИМПОРТА ПРЯМО В КОДЕ
# =====================================================================
if sys.platform == "win32":
    # Принудительно регистрируем папки с родными DLL от PyQt6 в поисковый путь Windows,
    # чтобы обойти конфликтующие или устаревшие библиотеки из окружения Conda.
    for path_str in sys.path:
        if "site-packages" in path_str:
            base_path = Path(path_str)
            possible_dll_dirs = [
                base_path / "pyqt6_qt6" / "Qt6" / "bin",
                base_path / "PyQt6" / "Qt6" / "bin",
                base_path / "PyQt6"
            ]
            for dll_dir in possible_dll_dirs:
                if dll_dir.exists():
                    os.add_dll_directory(str(dll_dir))
# =====================================================================

import ctypes
import time
import shutil

import markdown
import torch
import whisper
from PyQt6.QtCore import QTimer, Qt
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QPushButton, QLabel, QFileDialog, QProgressBar,
                             QTextBrowser, QHBoxLayout, QCheckBox, QMessageBox,
                             QComboBox, QLineEdit)
from PyQt6.QtGui import QIcon
from docx import Document
from dotenv import load_dotenv

load_dotenv()

from src.config import Config
from src.threads import ProcessingThread, RecordingThread
from src.stylesheet import PROTON_STYLESHEET_DARK, PROTON_STYLESHEET_LIGHT
from src.utils import apply_meeting_date_to_markdown, extract_meeting_date_from_markdown

if sys.platform == "win32":
    appid = "jukola.protonapp.meetingintelligence.v1"
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(appid)

config = Config()
DEVICE = config["device"] or ("cuda" if torch.cuda.is_available() else "cpu")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = Path(__file__).resolve().parent

TEMP_DIR = PROJECT_ROOT / config["paths"]["temp_dir"]
TEMP_DIR.mkdir(parents=True, exist_ok=True)


class CollapsibleBox(QWidget):
    def __init__(self, title="", parent=None):
        super().__init__(parent)
        self.title = title

        self.toggle_button = QPushButton()
        self.toggle_button.setCheckable(True)
        self.toggle_button.setChecked(False)
        self.toggle_button.toggled.connect(self.on_toggled)

        self.content_area = QWidget()
        self.content_layout = QVBoxLayout(self.content_area)
        self.content_layout.setContentsMargins(15, 5, 15, 5)

        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(0)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addWidget(self.toggle_button)
        main_layout.addWidget(self.content_area)

        self.is_collapsed = False
        self.update_title()

    def update_style(self, is_dark):
        """Динамическое обновление цвета текста кнопки в зависимости от темы"""
        color = "#ffffff" if is_dark else "#101010"
        self.toggle_button.setStyleSheet(f"""
            QPushButton {{
                text-align: left;
                padding: 8px;
                font-weight: bold;
                border: none;
                background: transparent;
                color: {color};
            }}
            QPushButton:hover {{
                background-color: rgba(128, 128, 128, 0.1);
            }}
        """)

    def on_toggled(self, checked):
        self.is_collapsed = checked
        self.content_area.setVisible(not self.is_collapsed)
        self.update_title()

    def update_title(self):
        arrow = "▶" if self.is_collapsed else "▼"
        self.toggle_button.setText(f"{arrow} {self.title}")


class ProtonApp(QMainWindow):
    def __init__(self):
        super().__init__()

        icon_path = os.fspath(BASE_DIR / "../assets/icon.ico")
        if not os.path.exists(icon_path):
            icon_path = os.fspath(BASE_DIR / "../assets/icon.png")
        icon = QIcon(icon_path)

        self.setWindowIcon(icon)
        self.setWindowTitle("Meeting Intelligence")
        self.setMinimumSize(950, 700)

        self.is_dark = True
        self.btn_toggle_theme = None
        
        self.protocol_data = None
        self.current_summary = ""
        self.current_transcript = ""
        self.selected_file = None
        self.thread = None
        self.rec_thread = None

        self.base_transcript = ""
        self.base_summary_md = ""
        self.base_full_transcript_md = ""
        self.speaker_ids: list[str] = []
        self.speaker_id_to_lineedit = {}

        self.speaker_mapping_widget = None
        self.speaker_mapping_layout = None
        self.speaker_mapping_apply_btn = None

        self.btn_select = None
        self.lbl_file = None
        self.chk_noise = None
        self.combo_lang = None
        self.lbl_date = None
        self.edit_date = None
        self.btn_start = None
        self.progress_bar = None
        self.lbl_status = None
        self.lbl_device = None
        self.text_viewer = None
        self.btn_export_md = None
        self.btn_export_docx = None
        self.btn_export_pdf = None

        self.audio_progress = None
        self.btn_record = None
        self.btn_pause = None

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_timer)
        self.start_time = 0

        raw_sum = config.get("summarization") or {}
        self._summarization_cfg = {
            "transcript_chunk_size": int(raw_sum.get("transcript_chunk_size", 7000)),
            "transcript_chunk_overlap": int(raw_sum.get("transcript_chunk_overlap", 400)),
            "merge_max_input_chars": int(raw_sum.get("merge_max_input_chars", 12000)),
            "merge_batch_size": int(raw_sum.get("merge_batch_size", 6)),
        }

        self.init_ui()
        self.apply_theme()

    def apply_theme(self):
        scrollbar_dark_qss = """
            QScrollBar:vertical {
                border: none;
                background: transparent;
                width: 8px;
                margin: 0px;
            }
            QScrollBar::handle:vertical {
                background: #4e4e62;
                min-height: 30px;
                border-radius: 4px;
            }
            QScrollBar::handle:vertical:hover {
                background: #686885;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
                background: none;
                height: 0px;
            }
            QScrollBar:horizontal {
                border: none;
                background: transparent;
                height: 8px;
                margin: 0px;
            }
            QScrollBar::handle:horizontal {
                background: #4e4e62;
                min-width: 30px;
                border-radius: 4px;
            }
            QScrollBar::handle:horizontal:hover {
                background: #686885;
            }
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
            QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
                background: none;
                width: 0px;
            }
        """

        scrollbar_light_qss = """
            QScrollBar:vertical {
                border: none;
                background: transparent;
                width: 8px;
                margin: 0px;
            }
            QScrollBar::handle:vertical {
                background: #c1c1d4;
                min-height: 30px;
                border-radius: 4px;
            }
            QScrollBar::handle:vertical:hover {
                background: #a2a2ba;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
                background: none;
                height: 0px;
            }
            QScrollBar:horizontal {
                border: none;
                background: transparent;
                height: 8px;
                margin: 0px;
            }
            QScrollBar::handle:horizontal {
                background: #c1c1d4;
                min-width: 30px;
                border-radius: 4px;
            }
            QScrollBar::handle:horizontal:hover {
                background: #a2a2ba;
            }
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
            QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
                background: none;
                width: 0px;
            }
        """

        lineedit_dark_patch = """
            QLineEdit {
                background-color: #1f1f2e;
                border: 1px solid #313145;
                border-radius: 6px;
                padding: 5px 10px;
                color: white;
                font-size: 13px;
            }
            QLineEdit:focus {
                border: 1px solid #6d4aff;
            }
        """
        lineedit_light_patch = """
            QLineEdit {
                background-color: #ffffff;
                border: 1px solid #d7d9ea;
                border-radius: 6px;
                padding: 5px 10px;
                color: #12121a;
                font-size: 13px;
            }
            QLineEdit:focus {
                border: 1px solid #6d4aff;
            }
        """

        if self.is_dark:
            self.setStyleSheet(PROTON_STYLESHEET_DARK + scrollbar_dark_qss + lineedit_dark_patch)
            if self.btn_toggle_theme is not None:
                self.btn_toggle_theme.setText("☀️ Светлая тема")
            if self.lbl_file is not None:
                self.lbl_file.setStyleSheet("color: #a0a0b5;")
        else:
            self.setStyleSheet(PROTON_STYLESHEET_LIGHT + scrollbar_light_qss + lineedit_light_patch)
            if self.btn_toggle_theme is not None:
                self.btn_toggle_theme.setText("🌙 Тёмная тема")
            if self.lbl_file is not None:
                self.lbl_file.setStyleSheet("color: #6f6f7f;")

        if getattr(self, "speaker_mapping_widget", None) is not None:
            self.speaker_mapping_widget.update_style(self.is_dark)

    def toggle_theme(self):
        self.is_dark = not self.is_dark
        self.apply_theme()
        if self.protocol_data or self.base_full_transcript_md:
            self._refresh_transcript_view()

    def init_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QVBoxLayout(main_widget)
        layout.setSpacing(15)
        layout.setContentsMargins(20, 20, 20, 20)

        control_layout = QHBoxLayout()

        self.btn_select = QPushButton("Выбрать Файл")
        self.btn_select.clicked.connect(self.select_file)

        self.lbl_file = QLabel("Файл не выбран")

        self.combo_lang = QComboBox()
        self.combo_lang.addItem("🌐 Автоопределение", None)
        sorted_languages = sorted(whisper.tokenizer.LANGUAGES.items(), key=lambda x: x[1])
        for code, name in sorted_languages:
            self.combo_lang.addItem(f"{name.capitalize()}", code)

        self.lbl_date = QLabel("Дата созвона:")
        self.edit_date = QLineEdit()
        self.edit_date.setPlaceholderText("ДД.ММ.ГГГГ")
        self.edit_date.setFixedWidth(140)
        self.edit_date.setToolTip(
            "Дата попадёт в отчёт автоматически, если модель не извлечёт её из транскрипта. "
            "Поле можно заполнить до обработки или изменить после — отчёт обновится."
        )
        self.edit_date.textChanged.connect(self._refresh_transcript_view)

        self.btn_toggle_theme = QPushButton("🌙 Тёмная тема")
        self.btn_toggle_theme.clicked.connect(self.toggle_theme)

        self.chk_noise = QCheckBox("Фильтр шумов")

        self.btn_start = QPushButton("Начать обработку")
        self.btn_start.clicked.connect(self.start_processing)
        self.btn_start.setEnabled(False)

        control_layout.addWidget(self.btn_select)
        control_layout.addWidget(self.lbl_file)
        control_layout.addStretch()
        control_layout.addWidget(self.btn_toggle_theme)
        control_layout.addWidget(self.combo_lang)
        control_layout.addWidget(self.lbl_date)
        control_layout.addWidget(self.edit_date)
        control_layout.addWidget(self.chk_noise)
        control_layout.addWidget(self.btn_start)

        layout.addLayout(control_layout)

        status_layout = QHBoxLayout()
        self.lbl_status = QLabel("Ожидание...")

        device_color = "#4CAF50" if DEVICE == "cuda" else "#f44336"
        self.lbl_device = QLabel(
            f"⚙️ Device: <span style='color:{device_color}; font-weight:bold;'>{DEVICE.upper()}</span>")

        status_layout.addWidget(self.lbl_status)
        status_layout.addStretch()
        status_layout.addWidget(self.lbl_device)

        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("%p")

        layout.addLayout(status_layout)
        layout.addWidget(self.progress_bar)

        self.text_viewer = QTextBrowser()
        self.text_viewer.setOpenExternalLinks(True)
        layout.addWidget(self.text_viewer)

        self.speaker_mapping_widget = CollapsibleBox("Маппинг спикеров (замена SPEAKER_XX)")
        self.speaker_mapping_widget.setVisible(False)
        self.speaker_mapping_layout = self.speaker_mapping_widget.content_layout
        self.speaker_mapping_layout.setSpacing(8)

        self.speaker_mapping_rows_container = QWidget()
        self.speaker_mapping_rows_layout = QVBoxLayout(self.speaker_mapping_rows_container)
        self.speaker_mapping_rows_layout.setSpacing(6)
        self.speaker_mapping_layout.addWidget(self.speaker_mapping_rows_container)

        btn_row = QHBoxLayout()
        self.speaker_mapping_apply_btn = QPushButton("Применить замены")
        self.speaker_mapping_apply_btn.clicked.connect(self.on_apply_speaker_mapping)
        self.speaker_mapping_apply_btn.setEnabled(False)
        btn_row.addWidget(self.speaker_mapping_apply_btn)
        btn_row.addStretch()
        self.speaker_mapping_layout.addLayout(btn_row)

        layout.addWidget(self.speaker_mapping_widget)

        export_layout = QHBoxLayout()
        self.btn_export_md = QPushButton("Скачать .md")
        self.btn_export_docx = QPushButton("Скачать .docx")
        self.btn_export_pdf = QPushButton("Скачать .pdf")

        for btn in [self.btn_export_md, self.btn_export_docx, self.btn_export_pdf]:
            btn.setEnabled(False)
            export_layout.addWidget(btn)

        self.btn_export_md.clicked.connect(lambda: self.export_file("md"))
        self.btn_export_docx.clicked.connect(lambda: self.export_file("docx"))
        self.btn_export_pdf.clicked.connect(lambda: self.export_file("pdf"))

        export_layout.addStretch()

        self.audio_progress = QProgressBar()
        self.audio_progress.setRange(0, 100)
        self.audio_progress.setValue(0)
        self.audio_progress.setTextVisible(False)
        self.audio_progress.setFixedWidth(120)
        self.audio_progress.setFixedHeight(6)
        self.audio_progress.setVisible(False)
        self.audio_progress.setStyleSheet("""
            QProgressBar {
                background-color: #1e1e24;
                border: 1px solid #3f3f46;
                border-radius: 3px;
            }
            QProgressBar::chunk {
                background-color: #10b981;
                border-radius: 2px;
            }
        """)

        self.btn_pause = QPushButton("⏸ Пауза")
        self.btn_pause.setEnabled(False)
        self.btn_pause.setVisible(False)
        self.btn_pause.clicked.connect(self.toggle_pause)

        self.btn_record = QPushButton("🎙 Запись")
        self.btn_record.setCheckable(True)
        self.btn_record.clicked.connect(self.toggle_recording)

        export_layout.addWidget(self.audio_progress, alignment=Qt.AlignmentFlag.AlignVCenter)
        export_layout.addWidget(self.btn_pause)
        export_layout.addWidget(self.btn_record)

        layout.addLayout(export_layout)

    def select_file(self):
        file_name, _ = QFileDialog.getOpenFileName(
            self, "Выберите медиафайл", "",
            "Media Files (*.mp3 *.wav *.m4a *.mp4 *.mkv *.avi *.mov *.webm)"
        )
        if file_name:
            allowed_exts = {".mp3", ".wav", ".m4a", ".mp4", ".mkv", ".avi", ".mov", ".webm"}
            suffix = Path(file_name).suffix.lower()
            if suffix not in allowed_exts:
                QMessageBox.warning(self, "Неподдерживаемый формат", f"Формат {suffix} не поддерживается.")
                return

            self.selected_file = file_name
            self.lbl_file.setText(Path(file_name).name)
            self.lbl_file.setToolTip(file_name)
            self.btn_start.setEnabled(True)

    def start_processing(self):
        if not self.selected_file or not Path(self.selected_file).exists():
            QMessageBox.warning(self, "Файл не найден", "Выберите существующий аудио/видеофайл.")
            return

        self.btn_start.setEnabled(False)
        self.btn_select.setEnabled(False)
        self.progress_bar.setValue(0)
        self.text_viewer.clear()

        selected_lang_code = self.combo_lang.currentData()
        noise_reduction = self.chk_noise.isChecked()

        self.start_time = time.time()
        self.timer.start(1000)
        self.update_timer()

        summary_cfg = getattr(self, "_summarization_cfg", None) or {}
        self.thread = ProcessingThread(
            self.selected_file,
            noise_reduction,
            selected_lang_code,
            summarization_cfg=summary_cfg,
            meeting_date=self.edit_date.text().strip(),
        )
        self.thread.progress.connect(self.update_progress)
        self.thread.finished.connect(self.on_finished)
        self.thread.error.connect(self.on_error)
        self.thread.start()

    def toggle_recording(self):
        if self.btn_record.isChecked():
            rec_path = str(TEMP_DIR / f"record_temp_{int(time.time())}.wav")
            
            self.btn_record.setText("⏹ Стоп")
            self.btn_record.setStyleSheet("background-color: #ef4444; color: white;")
            self.btn_pause.setVisible(True)
            self.btn_pause.setEnabled(True)
            self.audio_progress.setVisible(True)
            
            self.rec_thread = RecordingThread(output_path=rec_path)
            self.rec_thread.audio_level.connect(self.update_audio_level)
            self.rec_thread.finished_saved.connect(self.on_recording_finished)
            self.rec_thread.error.connect(self.on_recording_error)
            self.rec_thread.start()
        else:
            if hasattr(self, 'rec_thread') and self.rec_thread.isRunning():
                self.rec_thread.stop()
                self.rec_thread.wait()

    def toggle_pause(self):
        if hasattr(self, 'rec_thread'):
            is_paused = self.rec_thread.toggle_pause()
            if is_paused:
                self.btn_pause.setText("▶ Продолжить")
                self.btn_pause.setStyleSheet("background-color: #f59e0b; color: black;")
                self.audio_progress.setValue(0)
            else:
                self.btn_pause.setText("⏸ Пауза")
                self.btn_pause.setStyleSheet("")

    def update_audio_level(self, rms_value):
        level = int(rms_value * 400)
        self.audio_progress.setValue(min(level, 100))

    def _reset_recording_ui(self):
        self.btn_record.setChecked(False)
        self.btn_record.setText("🎙 Запись")
        self.btn_record.setStyleSheet("")
        self.btn_pause.setVisible(False)
        self.btn_pause.setEnabled(False)
        self.btn_pause.setText("⏸ Пауза")
        self.btn_pause.setStyleSheet("")
        self.audio_progress.setVisible(False)
        self.audio_progress.setValue(0)

    def on_recording_error(self, err):
        self._reset_recording_ui()
        QMessageBox.critical(
            self,
            "Ошибка записи",
            f"Не удалось начать запись с микрофона.\n\n{err}",
        )

    def on_recording_finished(self, temp_saved_path):
        self._reset_recording_ui()

        if not os.path.exists(temp_saved_path):
            QMessageBox.critical(self, "Ошибка записи", "Временный файл записи не найден.")
            return

        default_filename = f"Meeting_Record_{int(time.time())}.wav"
        file_path, _ = QFileDialog.getSaveFileName(
            self, 
            "Сохранить аудиозапись встречи", 
            default_filename, 
            "WAVE Files (*.wav)"
        )
        
        if not file_path:
            QMessageBox.information(self, "Запись отменена", "Сохранение отменено. Аудиозапись удалена.")
            try:
                os.remove(temp_saved_path)
            except Exception:
                pass
            return

        try:
            shutil.move(temp_saved_path, file_path)
            final_path = file_path
        except Exception as e:
            QMessageBox.warning(
                self, 
                "Ошибка перемещения", 
                f"Не удалось сохранить в выбранное место. Будет использован временный буфер.\nОшибка: {e}"
            )
            final_path = temp_saved_path

        self.selected_file = final_path
        
        if hasattr(self, 'lbl_file') and self.lbl_file is not None:
            self.lbl_file.setText(Path(final_path).name)
            self.lbl_file.setToolTip(final_path)
        
        self.start_processing()

    def update_timer(self):
        elapsed = int(time.time() - self.start_time)
        mins, secs = divmod(elapsed, 60)
        time_str = f"{mins:02d}:{secs:02d}"
        self.progress_bar.setFormat(f"%p%    |    Время: {time_str}")

    def update_progress(self, val, text):
        self.progress_bar.setValue(val)
        self.lbl_status.setText(text)

    @staticmethod
    def _apply_speaker_mapping(text: str, mapping: dict[str, str]) -> str:
        if not text or not mapping:
            return text
        out = text
        for spk_id, spk_name in mapping.items():
            if spk_name is None:
                continue
            out = out.replace(spk_id, spk_name)
        return out

    @staticmethod
    def _extract_speaker_ids_from_transcript_md(transcript_md: str) -> list[str]:
        import re
        if not transcript_md:
            return []
        ids = set(re.findall(r"\bSPEAKER_\d+\b", transcript_md))
        def key_fn(s: str) -> int:
            m = re.search(r"(\d+)$", s)
            return int(m.group(1)) if m else 10**9
        return sorted(ids, key=key_fn)

    def _get_user_speaker_mapping(self) -> dict[str, str]:
        mapping: dict[str, str] = {}
        for spk_id in self.speaker_ids:
            le = self.speaker_id_to_lineedit.get(spk_id)
            if le is None:
                continue
            val = (le.text() or "").strip()
            mapping[spk_id] = val if val else spk_id
        return mapping

    def render_protocol_to_md(self, protocol_data, mapping: dict) -> str:
        if not protocol_data:
            return "Данные протокола отсутствуют."

        data = protocol_data.model_dump() if hasattr(protocol_data, "model_dump") else protocol_data
        meta = data.get("metadata", {})

        user_defined_date = self.edit_date.text().strip()
        display_date = user_defined_date if user_defined_date else (meta.get("date") or "Не указана")

        md = "# 📋 Протокол совещания\n\n"
        md += f"**Дата:** {display_date}  \n"
        md += f"**Заказчик / Предприятие:** {meta.get('enterprise') or 'Не указано'}  \n"
        md += f"**Проект:** {meta.get('project') or 'Не указан'}  \n"
        md += f"**Этап проекта:** {meta.get('project_stage') or 'Не указан'}  \n"
        md += f"**Тема:** {meta.get('topic') or 'Не указана'}  \n\n"
        md += "---\n\n"

        md += "## 📌 Отметили\n"
        noted = data.get("noted", {})
        if noted.get("project_scope"):
            md += f"- **Рамки проекта:** {noted['project_scope']}\n"
        if noted.get("execution_plan"):
            md += f"- **План исполнения:** {noted['execution_plan']}\n"
        if noted.get("organizational_issues"):
            md += f"- **Орг. вопросы:** {noted['organizational_issues']}\n"
        if noted.get("general_discussion"):
            md += f"- **Ход обсуждения:** {noted['general_discussion']}\n"
        md += "\n"

        md += "## 🎯 Повестка\n"
        agenda = data.get("agenda", [])
        if agenda:
            for i, item in enumerate(agenda, 1):
                md += f"{i}. {item.get('topic')}\n"
        else:
            md += "*Повестка не определена.*\n"
        md += "\n"

        md += "## ✅ Решили (Action Items)\n"
        decisions = data.get("decisions", [])
        if decisions:
            md += "| Решение / Задача | Срок исполнения | Ответственный |\n"
            md += "|---|---|---|\n"
            for d in decisions:
                text = d.get("decision_text") or "-"
                deadline = d.get("deadline") or "-"
                resp_raw = d.get("responsible_person") or "-"
                md += f"| {text} | {deadline} | {mapping.get(resp_raw, resp_raw)} |\n"
        else:
            md += "*Задачи по итогам встречи не зафиксированы.*\n"
        md += "\n"

        md += "## 👥 Идентифицированные участники\n"
        participants = data.get("participants", [])
        if participants:
            md += "| Идентификатор | Имя / ФИО | Организация | Должность | Роль | Зона ответственности |\n"
            md += "|---|---|---|---|---|---|\n"
            for p in participants:
                spk_id = p.get("speaker_id") or ""
                gui_name = mapping.get(spk_id)
                full_name = gui_name if gui_name and gui_name != spk_id else (p.get("full_name") or spk_id)
                
                md += f"| {spk_id} | {full_name} | {p.get('organization') or '-'} | {p.get('position') or '-'} | {p.get('role') or '-'} | {p.get('responsibility_zone') or '-'} |\n"
        else:
            md += "*Информация об участниках отсутствует.*\n"
        
        return md

    def _refresh_transcript_view(self):
        if getattr(self, "text_viewer", None) is None:
            return
        mapping = self._get_user_speaker_mapping()
        user_date = self.edit_date.text().strip() if self.edit_date is not None else ""

        if self.protocol_data and not isinstance(self.protocol_data, str):
            self.current_summary = self.render_protocol_to_md(self.protocol_data, mapping)
        else:
            self.current_summary = self._apply_speaker_mapping(self.base_summary_md, mapping)

        if user_date:
            self.current_summary = apply_meeting_date_to_markdown(self.current_summary, user_date)

        self.current_transcript = self._apply_speaker_mapping(self.base_transcript, mapping)
        mapped_full_transcript_md = self._apply_speaker_mapping(self.base_full_transcript_md, mapping)

        combined_md = (
            f"{self.current_summary}\n\n"
            f"---\n\n"
            f"# 📜 Полный транскрипт встречи\n\n{mapped_full_transcript_md}"
        )
        
        border_color = "rgba(255, 255, 255, 0.2)" if self.is_dark else "rgba(0, 0, 0, 0.15)"
        header_bg = "rgba(255, 255, 255, 0.08)" if self.is_dark else "rgba(0, 0, 0, 0.04)"
        row_even_bg = "rgba(255, 255, 255, 0.03)" if self.is_dark else "rgba(0, 0, 0, 0.01)"
        
        table_style_patch = f"""
        <style>
            table {{
                border-collapse: collapse;
                width: 100%;
                margin: 15px 0;
            }}
            th, td {{
                border: 1px solid {border_color};
                padding: 10px 12px;
                text-align: left;
            }}
            th {{
                background-color: {header_bg};
                font-weight: bold;
            }}
            tr:nth-child(even) {{
                background-color: {row_even_bg};
            }}
        </style>
        """
        
        html = table_style_patch + markdown.markdown(
            combined_md, 
            extensions=['tables', 'fenced_code', 'sane_lists', 'nl2br']
        )
        self.text_viewer.setHtml(html)

    def on_apply_speaker_mapping(self):
        if not self.speaker_ids:
            return
        self._refresh_transcript_view()

    def on_finished(self, protocol_object, transcript):
        self.timer.stop()

        if isinstance(protocol_object, str):
            self.protocol_data = None
            self.base_summary_md = protocol_object
        else:
            self.protocol_data = protocol_object
            self.base_summary_md = ""

        self.base_full_transcript_md = transcript or ""
        self.base_transcript = "\n".join(
            [line.replace("**", "") for line in self.base_full_transcript_md.splitlines() if line.strip()]
        )

        detected_date = extract_meeting_date_from_markdown(self.base_summary_md)
        if not detected_date and self.protocol_data and not isinstance(self.protocol_data, str):
            data = self.protocol_data.model_dump() if hasattr(self.protocol_data, "model_dump") else self.protocol_data
            detected_date = (data.get("metadata") or {}).get("date") or data.get("date") or ""
        if detected_date:
            self.edit_date.blockSignals(True)
            self.edit_date.setText(detected_date)
            self.edit_date.blockSignals(False)

        self.speaker_ids = self._extract_speaker_ids_from_transcript_md(self.base_full_transcript_md)

        self.speaker_id_to_lineedit = {}
        for i in reversed(range(self.speaker_mapping_rows_layout.count())):
            item = self.speaker_mapping_rows_layout.takeAt(i)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
            elif item.layout() is not None:
                nested = item.layout()
                while nested.count():
                    child = nested.takeAt(0)
                    if child.widget() is not None:
                        child.widget().deleteLater()

        for spk_id in self.speaker_ids:
            row_widget = QWidget()
            row = QHBoxLayout(row_widget)
            row.setContentsMargins(0, 0, 0, 0)
            lbl = QLabel(f"Кого заменить в {spk_id}:")
            
            le = QLineEdit()
            default_text = ""
            
            if self.protocol_data:
                data = self.protocol_data.model_dump() if hasattr(self.protocol_data, "model_dump") else self.protocol_data
                for p in data.get("participants", []):
                    if p.get("speaker_id") == spk_id and p.get("full_name"):
                        default_text = p.get("full_name")
                        break
                        
            if not default_text:
                idx = self.speaker_ids.index(spk_id) + 1
                default_text = f"Участник {idx}"
                
            le.setText(default_text) 
            le.textChanged.connect(self._refresh_transcript_view)
            self.speaker_id_to_lineedit[spk_id] = le

            row.addWidget(lbl)
            row.addWidget(le, stretch=1)
            self.speaker_mapping_rows_layout.addWidget(row_widget)

        self.speaker_mapping_apply_btn.setEnabled(bool(self.speaker_ids))
        self._refresh_transcript_view()

        self.speaker_mapping_widget.setVisible(True)

        self.btn_start.setEnabled(True)
        self.btn_select.setEnabled(True)
        self.lbl_status.setText("Обработка завершена.")

        self.btn_export_md.setEnabled(True)
        self.btn_export_docx.setEnabled(True)
        self.btn_export_pdf.setEnabled(True)

    def on_error(self, err):
        self.timer.stop()
        QMessageBox.critical(self, "Ошибка", f"Произошла ошибка:\n{err}")
        self.btn_start.setEnabled(True)
        self.btn_select.setEnabled(True)
        self.lbl_status.setText("Ошибка при обработке.")

    def export_file(self, fmt):
        if not self.current_summary:
            QMessageBox.warning(self, "Экспорт", "Нет данных для сохранения.")
            return

        file_path, _ = QFileDialog.getSaveFileName(self, "Сохранить файл", f"Meeting_Result.{fmt}", f"*.{fmt}")
        if not file_path:
            return

        export_body = (
            f"{self.current_summary}\n\n---\n\n"
            f"# Полный транскрипт встречи\n\n{self.current_transcript}"
        )

        try:
            if fmt == "md":
                with open(file_path, "w", encoding="utf-8") as f:
                    f.write(export_body)
            elif fmt == "docx":
                html = markdown.markdown(
                    export_body,
                    extensions=["tables", "fenced_code", "sane_lists", "nl2br"],
                )
                try:
                    from htmldocx import HtmlToDocx
                    parser = HtmlToDocx()
                    if hasattr(parser, "parse_html_string"):
                        doc = parser.parse_html_string(html)
                    else:
                        doc = Document()
                        parser.add_html_to_document(html, doc)
                except Exception:
                    doc = Document()
                    for line in export_body.splitlines():
                        if line.startswith("# "):
                            doc.add_heading(line[2:].strip(), level=1)
                        elif line.startswith("## "):
                            doc.add_heading(line[3:].strip(), level=2)
                        elif line.startswith("### "):
                            doc.add_heading(line[4:].strip(), level=3)
                        else:
                            doc.add_paragraph(line)
                doc.save(file_path)
            elif fmt == "pdf":
                from PyQt6.QtGui import QTextDocument
                from PyQt6.QtPrintSupport import QPrinter

                printer = QPrinter(QPrinter.PrinterMode.HighResolution)
                printer.setOutputFormat(QPrinter.OutputFormat.PdfFormat)
                printer.setOutputFileName(file_path)
                html = markdown.markdown(
                    export_body,
                    extensions=["tables", "fenced_code", "sane_lists", "nl2br"],
                )
                document = QTextDocument()
                document.setHtml(html)
                print_fn = getattr(document, "print", None) or getattr(document, "print_")
                print_fn(printer)
            QMessageBox.information(self, "Успех", "Файл успешно сохранен!")
        except Exception as e:
            QMessageBox.critical(self, "Ошибка экспорта", f"Не удалось сохранить файл.\nОшибка: {e}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ProtonApp()
    window.show()
    sys.exit(app.exec())