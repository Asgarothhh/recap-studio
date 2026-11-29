FROM python:3.13-slim

ENV DEBIAN_FRONTEND=noninteractive
# Переменные для корректного проброса NVIDIA и работы X11
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
ENV DISPLAY=:99
ENV QT_QPA_PLATFORM=xcb
# Раскомментируй строку ниже, если PyQt6 все еще не запускается — она выведет точную причину
# ENV QT_DEBUG_PLUGINS=1 

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    git \
    wget \
    xvfb \
    x11vnc \
    fluxbox \
    novnc \
    websockify \
    x11-utils \
    libgl1 \
    libegl1 \
    libglib2.0-0 \
    libxkbcommon-x11-0 \
    libxcb-icccm4 \
    libxcb-image0 \
    libxcb-keysyms1 \
    libxcb-randr0 \
    libxcb-render-util0 \
    libxcb-xinerama0 \
    libxcb-xfixes0 \
    libxcb-cursor0 \
    libxrender1 \
    libxext6 \
    libfontconfig1 \
    libdbus-1-3 \
    portaudio19-dev \
    libasound2-dev \
    alsa-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 6080

RUN echo '#!/bin/bash\n\
# Удаляем lock-файлы X11 от предыдущих некорректных завершений\n\
rm -f /tmp/.X99-lock\n\
\n\
Xvfb :99 -screen 0 1920x1080x24 -ac +extension GLX +render -noreset &\n\
sleep 2\n\
fluxbox &\n\
x11vnc -display :99 -forever -nopw -shared -rfbport 5900 &\n\
websockify --web=/usr/share/novnc/ 6080 localhost:5900 &\n\
sleep 2\n\
\n\
echo "Запуск основного приложения..."\n\
python main.py\n\
\n\
# КРИТИЧНО: Если main.py упадет, контейнер продолжит работу.\n\
# Это позволит тебе зайти по http://IP:6080 и увидеть консоль или подключиться через exec для дебага.\n\
exec tail -f /dev/null' > /app/start.sh && chmod +x /app/start.sh

CMD ["/app/start.sh"]
