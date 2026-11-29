PROTON_STYLESHEET_DARK = """
QMainWindow, QWidget {
    background-color: #14141c;
    color: #f1f1f4;
    font-family: "Inter", "Segoe UI", sans-serif;
}
QPushButton {
    background-color: #6d4aff;
    color: white;
    border: none;
    border-radius: 6px;
    padding: 8px 16px;
    font-weight: bold;
    font-size: 13px;
}
QPushButton:hover {
    background-color: #8c72ff;
}
QPushButton:disabled {
    background-color: #313145;
    color: #6c6c85;
}
QProgressBar {
    background-color: #1f1f2e;
    border: 1px solid #313145;
    border-radius: 6px;
    text-align: center;
    color: white;
}
QProgressBar::chunk {
    background-color: #6d4aff;
    border-radius: 5px;
}
QTextBrowser {
    background-color: #1f1f2e;
    border: 1px solid #313145;
    border-radius: 8px;
    padding: 15px;
    font-size: 14px;
    line-height: 1.5;
}
QCheckBox { font-size: 13px; }
QCheckBox::indicator {
    width: 18px; height: 18px; border-radius: 4px;
    border: 2px solid #6d4aff; background-color: #1f1f2e;
}
QCheckBox::indicator:checked { background-color: #6d4aff; }
QLabel { font-size: 13px; }
QComboBox {
    background-color: #1f1f2e;
    border: 1px solid #313145;
    border-radius: 6px;
    padding: 5px 10px;
    color: white;
    font-size: 13px;
}
QComboBox::drop-down { border: none; }
"""

PROTON_STYLESHEET_LIGHT = """
QMainWindow, QWidget {
    background-color: #f6f7fb;
    color: #12121a;
    font-family: "Inter", "Segoe UI", sans-serif;
}
QPushButton {
    background-color: #6d4aff;
    color: white;
    border: none;
    border-radius: 6px;
    padding: 8px 16px;
    font-weight: bold;
    font-size: 13px;
}
QPushButton:hover {
    background-color: #8c72ff;
}
QPushButton:disabled {
    background-color: #e5e6f2;
    color: #7a7a8a;
}
QProgressBar {
    background-color: #ffffff;
    border: 1px solid #d7d9ea;
    border-radius: 6px;
    text-align: center;
    color: #12121a;
}
QProgressBar::chunk {
    background-color: #6d4aff;
    border-radius: 5px;
}
QTextBrowser {
    background-color: #ffffff;
    border: 1px solid #d7d9ea;
    border-radius: 8px;
    padding: 15px;
    font-size: 14px;
    line-height: 1.5;
    color: #12121a;
}
QCheckBox { font-size: 13px; }
QCheckBox::indicator {
    width: 18px; height: 18px; border-radius: 4px;
    border: 2px solid #6d4aff; background-color: #ffffff;
}
QCheckBox::indicator:checked { background-color: #6d4aff; }
QLabel { font-size: 13px; }
QComboBox {
    background-color: #ffffff;
    border: 1px solid #d7d9ea;
    border-radius: 6px;
    padding: 5px 10px;
    color: #12121a;
    font-size: 13px;
}
QComboBox::drop-down { border: none; }
"""

STYLE_CONSTANTS = {
    "background_color": "#14141c",      
    "form_container_color": "#1f1f2e",  
    "input_border_color": "#313145",     
    "input_error_color": "#ef4444",     
    "success_color": "#10b981",          
    "error_bg_color": "rgba(239, 68, 68, 0.1)",
    "success_bg_color": "rgba(16, 185, 129, 0.1)",
    "primary_button_color": "#6d4aff",   
    "primary_button_hover_color": "#8c72ff",
    "text_color": "#f1f1f4",             
    "text_secondary_color": "#6c6c85",   
    "link_color": "#6d4aff",
    "font_family": '"Inter", "Segoe UI", sans-serif',
}
