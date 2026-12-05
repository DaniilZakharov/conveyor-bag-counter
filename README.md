# Conveyor Bag Counter

Сервис компьютерного зрения для подсчета мешков на конвейере, разбиения погрузки по рейсам и детекции аномалий.

Обучение модели (`MMDetection 3.x`, `RTMDet-tiny`) отделено от production-инференса: в контейнере работают только `onnxruntime`, `opencv-python-headless`, `numpy` и `ffmpeg` (без PyTorch и OpenMMLab). Есть веб-интерфейс с калибровкой линии подсчета, WebSocket-телеметрией, галереей кадров пересечений и экспортом в CSV/JSON/ZIP/Label Studio.

---

## Демо

### Веб-интерфейс и полный пайплайн (калибровка линии, live WebSocket, плеер, аналитика и галерея пересечений)
https://github.com/user-attachments/assets/974d0c37-a6d8-4962-bc95-7780fc397029

### OOD стресс-тест модели (`RTMDet-tiny`, unseen-сегмент)
https://github.com/user-attachments/assets/f54c4efb-032c-4391-afb6-4c54d5d456af

---

## Архитектура

```mermaid
flowchart TD
    subgraph UI["Web UI (Vanilla JS / Canvas)"]
        Preview["Client-side Frame Preview\n(HTML5 canvas, fallback: /preview-frame)"]
        Calib["ROI Line Calibrator"]
        WSClient["WebSocket Telemetry"]
        Player["H.264 Player & Crossings Gallery"]
    end

    subgraph API["FastAPI Service (Port 8000)"]
        TasksAPI["/api/tasks (upload, status, download)"]
        AnalyticsAPI["/api/tasks/*/analytics, crossings, exports"]
        SystemAPI["/api/system (info, benchmark) & /health"]
        WSHub["WebSocketConnectionManager"]
        Watchdog["Startup Watchdog (PROCESSING/QUEUED recovery)"]
        DB[("SQLite (aiosqlite)")]
    end

    subgraph Worker["Worker Process (multiprocessing.Process)"]
        Queue[("IPC task_queue / result_queue")]
        subgraph CV["VideoPipeline"]
            Det["ONNXBagDetector (RTMDet-tiny ONNX)"]
            Trk["ByteTrackTracker (Kalman + 3-stage matching)"]
            State["ConveyorStateDetector (FORWARD/REVERSE/IDLE)"]
            Cnt["LineZoneCounter (+1 / -1, normal projection)"]
            Trucks["TruckSessionManager (batch split & deductions)"]
            Anom["Anomaly Detectors (6 strategies + BaselineCalibrator)"]
            Enc["FFmpegVideoEncoder (libx264, yuv420p, +faststart)"]
        end
    end

    Calib -->|"POST /api/tasks/upload (+ line coords)"| TasksAPI
    TasksAPI --> DB
    TasksAPI --> Queue
    Watchdog --> DB
    Queue --> CV
    Det --> Trk --> State --> Cnt --> Trucks
    Trk --> Anom
    Cnt --> Enc
    CV -->|"progress & anomalies"| Queue
    Queue -->|"persist & broadcast"| DB
    Queue --> WSHub --> WSClient
    Player --> TasksAPI
    Player --> AnalyticsAPI
```

### Поток обработки задачи
1. Пользователь выбирает видео в UI. Первый кадр извлекается в браузере через `<video>` + `<canvas>` без загрузки файла на сервер (для AVI/MKV с неподдерживаемым кодеком используется fallback `POST /api/tasks/preview-frame` с лимитом размера).
2. После выбора линии подсчета `POST /api/tasks/upload` валидирует файл в thread pool, масштабирует координаты линии к разрешению видео и кладет задачу в `task_queue`.
3. Выделенный `multiprocessing.Process` воркер (модель прогрета при старте) прогоняет `VideoPipeline`, кодирует размеченный H.264 MP4 через `ffmpeg` и шлет прогресс в SQLite и WebSocket.
4. При рестарте контейнера `watchdog` переводит оборванные `PROCESSING`/`QUEUED` задачи в `FAILED`. Если воркер падает в рантайме, `TaskQueueManager` помечает активную задачу как ошибочную и перезапускает процесс.

---

## Production-инференс и запуск

Инференс работает через `ONNXBagDetector` ([`src/cv/detector.py`](src/cv/detector.py)) без `torch`, `mmdet`, `mmcv` и `mmengine`.

- **Экспорт в ONNX**: [`src/cv/export_onnx.py`](src/cv/export_onnx.py) оборачивает `RTMDet-tiny` (`extract_feat -> bbox_head` + декодирование расстояний по заранее рассчитанным grid priors) и экспортирует модель в ONNX (opset 17, динамический `batch_size`, без `mmdeploy`). Параметры `input_height`, `input_width`, `mean_bgr`, `std_bgr`, `pad_value`, `nms_iou_threshold` и список классов вшиваются в метаданные ONNX-файла.
- **Препроцессинг и паритет**: `preprocess_rtmdet_frame` воспроизводит `Resize(keep_ratio=True) + Pad(114) + BGR normalization` из MMDetection 3.x через `cv2.split` и предвычисленные `float32` LUT прямо в переиспользуемый NCHW-буфер (побитовое совпадение с NumPy-эталоном); `verify_onnx_parity()` сверяет тензоры и детекции с `mmdet.apis.inference_detector`.

### Docker

В [`Dockerfile`](Dockerfile) два multi-stage таргета с воспроизводимой установкой из `uv.lock`:
- `runtime-cpu` (по умолчанию) — `python:3.11-slim` + `onnxruntime` + `ffmpeg`;
- `runtime-gpu` — `nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04` + `onnxruntime-gpu` + `ffmpeg`.

Модель вшита в образ (`/app/models/rtmdet_tiny_bag.onnx`), поэтому host-volume `/app/data/*` ее не перекрывает. В `docker-compose.yml` задан `DETECTOR_BACKEND=onnx`, чтобы исключить скрытый откат в эвристику.

```bash
# CPU-контейнер (нужен только Docker)
docker compose up --build

# GPU-контейнер (NVIDIA Driver + nvidia-container-toolkit)
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

Веб-интерфейс: `http://localhost:8000`, healthcheck: `GET http://localhost:8000/health`.

### Локальный запуск

```bash
uv sync --extra dev
uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

---

## Логика подсчета и трекинга

### 1. Трекинг и подавление дубликатов (`src/cv/detector.py`, `src/cv/tracker.py`)
- **Двухэтапная ассоциация ByteTrack**: сначала треки сопоставляются с уверенными детекциями (`≥ TRACK_HIGH_THRESH`) по IoU внутри дистанционного гейта (с fallback по центрам), затем несопоставленные треки добирают низкоуверенные детекции (`TRACK_LOW_THRESH..TRACK_HIGH_THRESH`), чтобы не терять мешки при перекрытиях.
- **Фильтр Калмана (Constant Velocity)**: удерживает трек при пропусках детекций до `TRACK_BUFFER_FRAMES = 30`. Для зрелых треков (`age ≥ 6`) радиус ассоциации расширен на случай резкого реверса ленты.
- **Stage 3 short-range re-ID**: потерянный на несколько кадров трек восстанавливает прежний ID при повторном появлении в масштабируемом радиусе.
- **Вложенные дубликаты**: после NMS `suppress_nested_duplicates()` убирает менее уверенный бокс, если ≥ 72% его площади лежит внутри другого бокса.

### 2. Пересечение линии и реверс ленты (`src/cv/counter.py`, `src/cv/conveyor_state.py`)
- **Геометрия пересечения**: проверяется пересечение отрезка движения `(prev_center -> curr_center)` с отрезком линии подсчета (2D CCW); направление (`FORWARD` / `REVERSE`) определяется знаком изменения векторного произведения.
- **Состояние конвейера (`ConveyorStateDetector`)**: медианный вектор скорости активных треков проецируется на нормаль линии; переключение `FORWARD` / `REVERSE` требует `hysteresis_frames` кадров подряд, что блокирует ложные `+1` при откате и `-1` при нормальном ходе.
- **Кинематические фильтры и cooldown**: отсекаются треки младше `min_track_age`, телепортации ID, микродрожание и движения без проекции на нормаль линии; раздельные `counted_forward_ids` / `counted_reverse_ids` и per-direction cooldown не дают повторно считать мешок при остановке на линии.
- **Партии погрузки (`TruckSessionManager`)**: `FORWARD`-пересечения пополняют счетчик текущей фуры (новый рейс открывается после паузы конвейера), `REVERSE` вычитают `-1` и из общего итога, и из `loaded_bags_count` текущей фуры.

### 3. Разные разрешения, кодеки и диагностика
- Линия подсчета (с канваса `640x360` или в `[0..1]`), дистанционные гейты, пороги площади, зоны калибровки аномалий и HUD масштабируются от фактического `(width, height)` видео.
- [`src/cv/encoder.py`](src/cv/encoder.py) применяет `-vf scale=trunc(iw/2)*2:trunc(ih/2)*2` (защита `libx264 + yuv420p` от нечетных размеров кадра) и проверяет `returncode` / `stderr` FFmpeg, переводя сбой кодирования в `FAILED`.
- На каждое событие `+1`/`-1` сохраняется keyframe для галереи UI (с переходом к таймкоду и выгрузкой в ZIP). При `DEBUG_CV=1` [`DebugLogger`](src/cv/debug_logger.py) пишет `debug_tracks.csv` и `debug_crossings.csv` с причиной принятия/отклонения каждого кандидата (`disp_too_small`, `conveyor_state==REVERSE`, `fwd_cooldown` и др.).

---

## Детекция аномалий

Все детекторы реализуют `BaseAnomalyDetector` ([`src/cv/base.py`](src/cv/base.py)). Для статистических порогов размеров `AnomalyBaselineCalibrator` ([`src/cv/anomalies/baseline.py`](src/cv/anomalies/baseline.py)) на первых `WARMUP_BAG_COUNT` зрелых мешках строит линейную зависимость площади от вертикальной координаты `area(cy)`, компенсируя перспективу камеры.

| Тип | Модуль | Условие срабатывания | Severity |
| :--- | :--- | :--- | :--- |
| `conveyor_jam` | [`jam.py`](src/cv/anomalies/jam.py) | Скорость трека ниже порога ≥ `JAM_DURATION_SEC` (с учетом FPS видео и защитой от дрожания) | `CRITICAL` |
| `bag_overlap` | [`overlap.py`](src/cv/anomalies/overlap.py) | Площадь бокса ≥ `1.80x` от `expected_area_at(cy)` | `WARNING` |
| `reverse_motion` | [`reverse.py`](src/cv/anomalies/reverse.py) | Отклонение скорости трека ≥ 120° от направления потока при `conveyor_state != REVERSE` | `WARNING` |
| `abnormal_size` | [`abnormal_size.py`](src/cv/anomalies/abnormal_size.py) | Площадь бокса ≤ `0.35x` от `expected_area_at(cy)` в рабочей зоне ленты | `INFO` |
| `confidence_dip` | [`confidence_dip.py`](src/cv/anomalies/confidence_dip.py) | Падение уверенности трека ниже `CONFIDENCE_DIP_THRESHOLD` | `INFO` |
| `video_source_issue` | [`video_source.py`](src/cv/anomalies/video_source.py) | Черный кадр (`mean brightness < 10`) или заморозка потока (`absdiff < SOURCE_FREEZE_DIFF_THRESHOLD` в течение 3 с) | `CRITICAL` / `WARNING` |

Кадры с аномалиями можно отправлять из UI в очередь Active Learning (`POST /api/tasks/{id}/anomalies/{idx}/feedback`) и выгружать в JSON-формате Label Studio.

---

## Метрики и производительность

### Качество детектора (`RTMDet-tiny`, класс `bag`)
Temporal validation split (последние 30% видео, чекпоинт `rtmdet_tiny_bag_v2`):

| Метрика | Значение |
| :--- | ---: |
| `coco/bbox_mAP` (`0.50:0.95`) | `0.793` |
| `coco/bbox_mAP_50` | `0.907` |
| `coco/bbox_mAP_75` | `0.843` |

### Оптимизация и производительность пайплайна

Профилировка headless-пайплайна на реальном видео `input.mp4` (`640x360`, 25 FPS) показала, что NumPy-препроцессинг в `preprocess_rtmdet_frame` (покадровое выделение canvas + `astype(float32)` + нормализация + `transpose`) занимал `5.21 ms` — 35.6% времени кадра. Замена на `cv2.split` + предвычисленные 256-элементные `float32` LUT с переиспользованием NCHW-буфера и кэшированием padding-зоны сократила препроцессинг в **15.3 раза** (`5.21 → 0.34 ms`) и заодно снизила latency `session.run` (`8.24 → 6.47 ms` за счет горячего буфера в кэше), подняв headless throughput с **68.3 до 127.1 FPS** (**+86%**) при побитовом сохранении точности (на полном 10-минутном видео из 14 999 кадров: **124/124 мешка**, **2 фуры**).

Ориентир для оценки под любое железо: для стандартной камеры `25 FPS` бюджет кадра составляет **`40.0 ms`**. Вся CPU-логика пайплайна после оптимизации (декодирование + препроцессинг + NMS + ByteTrack + счетчик + 6 аномалий) занимает **`1.39 ms/кадр`** (~3.5% бюджета), поэтому итоговая скорость на конкретном сервере определяется почти целиком временем инференса ONNX-модели (`21.23 МБ`, `640x640`, FP32):

| Сценарий | Железо / провайдер | Latency | Throughput | Запас к 25 FPS |
| :--- | :--- | ---: | ---: | ---: |
| Полный headless-пайплайн (3000 кадров) | RTX 4070 Ti (`CUDAExecutionProvider`, Docker) | `7.87 ms/кадр` | **127.1 FPS** | **~5.1× real-time** |
| Полный headless-пайплайн (все 14 999 кадров) | RTX 4070 Ti (`CUDAExecutionProvider`, Docker) | `7.77 ms/кадр` | **128.7 FPS** | **~5.1× real-time** |
| Чистый ONNX инференс, `Batch = 1` | RTX 4070 Ti (`CUDAExecutionProvider`) | `5.76 ms/батч` | **173.6 FPS** | ~7 камер |
| Чистый ONNX инференс, `Batch = 4` | RTX 4070 Ti (`CUDAExecutionProvider`) | `11.39 ms/батч` | **351.3 FPS** | ~14 камер |
| Чистый ONNX инференс, `Batch = 8` | RTX 4070 Ti (`CUDAExecutionProvider`) | `18.92 ms/батч` | **422.9 FPS** | ~17 камер |
| Чистый ONNX инференс, `Batch = 1` (без GPU) | AMD Ryzen 5 7500F (`CPUExecutionProvider`) | `45.4 ms` (`p95 49.2 ms`) | **22.0 FPS** | ~0.9× real-time |

Разбивка полного headless-прогона на GPU (`7.87 ms/кадр`): `cv2.read` `0.29 ms` · `preprocess` `0.34 ms` · `ONNX GPU` `6.47 ms` · `NMS/postprocess` `0.23 ms` · `ByteTrack + Calibrator` `0.09 ms` · `State + Counter + Trucks` `0.06 ms` · `6 аномалий` `0.38 ms`.

### Команды экспорта, паритета и бенчмарка

```bash
# Экспорт .pth -> .onnx и проверка паритета (в training-окружении с mmdet/torch)
python scripts/benchmark_onnx.py --verify-parity --export-only

# Замер ONNX-инференса на текущем железе (работает без PyTorch)
uv run python scripts/benchmark_onnx.py --skip-export --iterations 50
```

---

## Структура репозитория и API

```text
config/
  settings.py                  # Pydantic Settings (env-конфигурация)
  rtmdet_tiny_bag_config.py    # Конфиг обучения MMDetection 3.x (offline)
src/
  api/
    main.py                    # FastAPI app, lifespan, WebSockets, static UI
    ws_manager.py              # WebSocket pub/sub по задачам и дашборду
    routers/tasks.py           # /preview-frame, /upload, /{id}, /{id}/download
    routers/analytics.py       # /analytics, /trucks, /crossings, CSV/JSON/ZIP, Active Learning
    routers/system.py          # /api/system/info, /api/system/benchmark
    schemas/                   # Pydantic v2 контракты API
  core/
    database.py                # Async SQLite (tasks, anomalies)
    task_queue.py              # multiprocessing.Process воркер, IPC, авто-перезапуск
    watchdog.py                # Восстановление зависших PROCESSING/QUEUED задач
  cv/
    detector.py                # ONNXBagDetector (prod), MMDetectionDetector (optional)
    tracker.py                 # ByteTrack + Kalman + short-range re-ID
    conveyor_state.py          # Конечный автомат направления ленты с гистерезисом
    counter.py                 # LineZoneCounter (+1 / -1, проекция на нормаль)
    session_manager.py         # Сегментация рейсов погрузки транспорта
    anomalies/                 # 6 стратегий аномалий + AnomalyBaselineCalibrator
    encoder.py                 # FFmpeg H.264 pipe (yuv420p, +faststart)
    pipeline.py                # Сборка полного CV-пайплайна
    export_onnx.py             # Экспорт RTMDet в ONNX, проверка паритета, бенчмарк
  static/                      # SPA веб-интерфейс (HTML/CSS/JS)
scripts/                       # Подготовка датасета, обучение, A/B-валидация, бенчмарки
tests/                         # 74 теста (pytest)
docs/decisions.md              # Architecture Decision Records (ADR-001..007)
```

### Основные эндпоинты
- `POST /api/tasks/upload` — загрузка видео, валидация, масштабирование ROI-линии, постановка в очередь.
- `GET /api/tasks`, `GET /api/tasks/{id}`, `GET /api/tasks/{id}/download` — список, статус и скачивание размеченного MP4.
- `GET /api/tasks/{id}/analytics`, `/trucks`, `/crossings`, `/export/{csv,json,trucks.csv,crossings.zip}` — аналитика, кейфреймы и выгрузки.
- `WS /ws/tasks/{id}`, `WS /ws/dashboard` — поток прогресса, FPS, счетчика и аномалий в реальном времени.
- `GET /health`, `GET /api/system/info`, `GET /api/system/benchmark` — диагностика и бенчмарк.

### Проверки качества (CI)

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src/ config/
uv run pytest -q --tb=short
```

Архитектурные решения зафиксированы в [`docs/decisions.md`](docs/decisions.md) (ADR-001..007).

---

## Ограничения

- **Single-node исполнение**: встроенный `multiprocessing.Process` + SQLite упрощает деплой до `docker compose up`, но для горизонтального масштабирования на несколько GPU-узлов потребуется вынести очередь в Redis + Celery/ARQ и БД в PostgreSQL.
- **Домен модели**: `rtmdet_tiny_bag.onnx` обучена на одном типе конвейера и мешков. Геометрия пайплайна адаптируется к любым разрешениям и направлениям ленты, но при смене типа мешков/освещения может потребоваться дообучение (для этого в UI встроен экспорт проблемных кадров в Label Studio).
- **Безопасность и хранение файлов**: проект рассчитан на закрытый контур — нет аутентификации, rate limiting и автоматической TTL-очистки старых файлов в `data/uploads/` и `data/outputs/`.
