/**
 * Контроллер веб-приложения подсчёта мешков на конвейере
 * Управляет интерактивной калибровкой линии ROI на кадре видео, отправкой задач,
 * WebSocket-стримингом в реальном времени, доразметкой Active Learning и бенчмарком ONNX.
 */

const ANOMALY_TYPE_LABELS = {
  conveyor_jam: 'Затор конвейера',
  bag_overlap: 'Сдвоенные мешки',
  reverse_motion: 'Обратный ход',
  abnormal_size: 'Аномальный размер',
  confidence_dip: 'Падение уверенности',
  video_source_issue: 'Сбой видеопотока',
};

const SEVERITY_LABELS = {
  critical: 'Критическая',
  warning: 'Предупреждение',
  info: 'Инфо',
};

const STATUS_LABELS = {
  QUEUED: 'В ОЧЕРЕДИ',
  PENDING: 'В ОЧЕРЕДИ',
  UPLOADING: 'ЗАГРУЗКА',
  PROCESSING: 'ОБРАБОТКА',
  COMPLETED: 'ЗАВЕРШЕНО',
  FAILED: 'ОШИБКА',
};

function escapeHtml(value) {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

class ToastManager {
  static show(message, type = 'info') {
    const container = document.getElementById('toast-container');
    if (!container) return;

    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    const icon = type === 'success' ? '✅' : (type === 'error' ? '❌' : 'ℹ️');
    toast.innerHTML = `<span>${icon}</span> <span>${escapeHtml(message)}</span>`;

    container.appendChild(toast);
    setTimeout(() => {
      toast.style.opacity = '0';
      toast.style.transform = 'translateX(30px)';
      toast.style.transition = 'all 0.3s ease';
      setTimeout(() => toast.remove(), 300);
    }, 4000);
  }
}

class CanvasROICalibrator {
  constructor(canvas, onCoordsChange) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.onCoordsChange = onCoordsChange;

    // Координаты по умолчанию в пространстве 640x360
    this.line = {
      start: { x: 34, y: 317 },
      end: { x: 263, y: 314 },
    };

    this.frameImage = null;
    this.activeHandle = null; // 'start' | 'end' | null
    this.handleRadius = 14;

    this.bindEvents();
    this.draw();
  }

  setFrameImage(imageOrVideo) {
    this.frameImage = imageOrVideo;
    this.draw();
  }

  setCoordinates(x1, y1, x2, y2) {
    this.line.start = { x: Math.round(x1), y: Math.round(y1) };
    this.line.end = { x: Math.round(x2), y: Math.round(y2) };
    this.draw();
    if (this.onCoordsChange) {
      this.onCoordsChange(this.line.start, this.line.end);
    }
  }

  getCoordinates() {
    return {
      startX: this.line.start.x,
      startY: this.line.start.y,
      endX: this.line.end.x,
      endY: this.line.end.y,
    };
  }

  bindEvents() {
    const getCanvasPos = (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const clientX = e.touches ? e.touches[0].clientX : e.clientX;
      const clientY = e.touches ? e.touches[0].clientY : e.clientY;
      const scaleX = this.canvas.width / rect.width;
      const scaleY = this.canvas.height / rect.height;
      return {
        x: (clientX - rect.left) * scaleX,
        y: (clientY - rect.top) * scaleY,
      };
    };

    const onPointerDown = (e) => {
      const pos = getCanvasPos(e);
      const dStart = Math.hypot(pos.x - this.line.start.x, pos.y - this.line.start.y);
      const dEnd = Math.hypot(pos.x - this.line.end.x, pos.y - this.line.end.y);

      if (dStart <= this.handleRadius + 10) {
        this.activeHandle = 'start';
      } else if (dEnd <= this.handleRadius + 10) {
        this.activeHandle = 'end';
      }
    };

    const onPointerMove = (e) => {
      if (!this.activeHandle) {
        const pos = getCanvasPos(e);
        const dStart = Math.hypot(pos.x - this.line.start.x, pos.y - this.line.start.y);
        const dEnd = Math.hypot(pos.x - this.line.end.x, pos.y - this.line.end.y);
        this.canvas.style.cursor = (dStart <= this.handleRadius + 10 || dEnd <= this.handleRadius + 10) ? 'grab' : 'crosshair';
        return;
      }

      e.preventDefault();
      const pos = getCanvasPos(e);
      const clampedX = Math.max(10, Math.min(this.canvas.width - 10, Math.round(pos.x)));
      const clampedY = Math.max(10, Math.min(this.canvas.height - 10, Math.round(pos.y)));

      if (this.activeHandle === 'start') {
        this.line.start.x = clampedX;
        this.line.start.y = clampedY;
      } else if (this.activeHandle === 'end') {
        this.line.end.x = clampedX;
        this.line.end.y = clampedY;
      }

      this.draw();
      if (this.onCoordsChange) {
        this.onCoordsChange(this.line.start, this.line.end);
      }
    };

    const onPointerUp = () => {
      this.activeHandle = null;
    };

    this.canvas.addEventListener('mousedown', onPointerDown);
    window.addEventListener('mousemove', onPointerMove);
    window.addEventListener('mouseup', onPointerUp);

    this.canvas.addEventListener('touchstart', onPointerDown, { passive: false });
    window.addEventListener('touchmove', onPointerMove, { passive: false });
    window.addEventListener('touchend', onPointerUp);
  }

  draw() {
    const { ctx, canvas } = this;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // 1. Отрисовка фонового кадра видео
    if (this.frameImage) {
      ctx.drawImage(this.frameImage, 0, 0, canvas.width, canvas.height);
      // Легкое затемнение для контраста
      ctx.fillStyle = 'rgba(9, 13, 22, 0.2)';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
    } else {
      ctx.fillStyle = '#0b0f19';
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      ctx.fillStyle = 'rgba(56, 189, 248, 0.05)';
      ctx.beginPath();
      ctx.moveTo(260, 60);
      ctx.lineTo(380, 60);
      ctx.lineTo(250, 220);
      ctx.lineTo(175, 360);
      ctx.lineTo(30, 360);
      ctx.closePath();
      ctx.fill();
    }

    const { start, end } = this.line;

    // 2. Линия подсчета с неоновым свечением
    ctx.save();
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 4;
    ctx.shadowColor = '#38bdf8';
    ctx.shadowBlur = 14;

    ctx.beginPath();
    ctx.moveTo(start.x, start.y);
    ctx.lineTo(end.x, end.y);
    ctx.stroke();
    ctx.restore();

    // 3. Стрелка и метка направления
    const midX = (start.x + end.x) / 2;
    const midY = (start.y + end.y) / 2;

    ctx.save();
    ctx.fillStyle = '#ffffff';
    ctx.shadowColor = '#000000';
    ctx.shadowBlur = 6;
    ctx.font = 'bold 11px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('ЛИНИЯ ПОДСЧЁТА (НАПРАВЛЕНИЕ ➔)', midX, midY - 14);
    ctx.restore();

    // 4. Зеленый маркер начала
    this.drawHandle(start.x, start.y, '#10b981', 'НАЧАЛО (A)');

    // 5. Красный маркер конца
    this.drawHandle(end.x, end.y, '#f43f5e', 'КОНЕЦ (B)');
  }

  drawHandle(x, y, color, label) {
    const ctx = this.ctx;
    ctx.save();
    ctx.shadowColor = color;
    ctx.shadowBlur = 16;

    // Внешнее неоновое кольцо
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(x, y, this.handleRadius, 0, Math.PI * 2);
    ctx.fill();

    // Внутреннее светлое ядро
    ctx.fillStyle = '#ffffff';
    ctx.beginPath();
    ctx.arc(x, y, this.handleRadius - 5, 0, Math.PI * 2);
    ctx.fill();

    // Текстовая подпись
    ctx.shadowColor = '#000000';
    ctx.shadowBlur = 4;
    ctx.fillStyle = '#ffffff';
    ctx.font = 'bold 10px JetBrains Mono, monospace';
    ctx.textAlign = 'center';
    ctx.fillText(label, x, y + this.handleRadius + 14);

    ctx.restore();
  }
}

class AppController {
  constructor() {
    this.currentTaskId = null;
    this.selectedVideoFile = null;
    this.ws = null;
    this.calibrator = null;

    this.initElements();
    this.initCalibrator();
    this.bindEvents();
    this.fetchSystemHealth();
    this.fetchTaskHistory();
    this.fetchActiveLearningQueue();
  }

  initElements() {
    // Загрузка и калибровка
    this.dropzone = document.getElementById('dropzone');
    this.fileInput = document.getElementById('file-input');
    this.btnBrowse = document.getElementById('btn-browse-file');
    this.uploadSection = document.getElementById('upload-section');
    this.calibrationSection = document.getElementById('calibration-section');
    this.roiCanvas = document.getElementById('roi-canvas');
    this.coordStartVal = document.getElementById('coord-start-val');
    this.coordEndVal = document.getElementById('coord-end-val');
    this.btnStartWithLine = document.getElementById('btn-start-with-line');
    this.btnCancelCalibration = document.getElementById('btn-cancel-calibration');

    // Пресеты
    this.presetDefault = document.getElementById('preset-default');
    this.presetHorizontal = document.getElementById('preset-horizontal');
    this.presetVertical = document.getElementById('preset-vertical');
    this.presetReset = document.getElementById('preset-reset');

    // Монитор
    this.monitorSection = document.getElementById('monitor-section');
    this.monitorTaskId = document.getElementById('monitor-task-id');
    this.monitorStatusTag = document.getElementById('monitor-status-tag');
    this.kpiBagCount = document.getElementById('kpi-bag-count');
    this.kpiAnomaliesCount = document.getElementById('kpi-anomalies-count');
    this.kpiFps = document.getElementById('kpi-fps');
    this.kpiFrames = document.getElementById('kpi-frames');
    this.progressFill = document.getElementById('progress-fill');
    this.progressPercentLabel = document.getElementById('progress-percent-label');
    this.progressEtaLabel = document.getElementById('progress-eta-label');

    // Результаты и аналитика
    this.resultsSection = document.getElementById('results-section');
    this.anomaliesTableBody = document.getElementById('anomalies-table-body');
    this.anomaliesTotalBadge = document.getElementById('anomalies-total-badge');
    this.trucksTableBody = document.getElementById('trucks-table-body');
    this.trucksTotalBadge = document.getElementById('trucks-total-badge');
    this.btnDownloadVideo = document.getElementById('btn-download-video');
    this.btnExportTrucks = document.getElementById('btn-export-trucks');
    this.btnExportCsv = document.getElementById('btn-export-csv');
    this.btnExportJson = document.getElementById('btn-export-json');
    this.crossingsGalleryGrid = document.getElementById('crossings-gallery-grid');
    this.crossingsTotalBadge = document.getElementById('crossings-total-badge');
    this.btnExportCrossingsZip = document.getElementById('btn-export-crossings-zip');

    // История и статус
    this.historyTableBody = document.getElementById('history-table-body');
    this.statusBadgeText = document.getElementById('system-status-text');
    this.alQueueCount = document.getElementById('al-queue-count');

    // Модальное окно бенчмарка
    this.btnOpenBenchmark = document.getElementById('btn-open-benchmark');
    this.benchmarkModal = document.getElementById('benchmark-modal');
    this.btnCloseBenchmark = document.getElementById('btn-close-benchmark');
    this.btnRunBenchmarkNow = document.getElementById('btn-run-benchmark-now');
    this.benchmarkLoading = document.getElementById('benchmark-loading');
    this.benchmarkResultsContent = document.getElementById('benchmark-results-content');
    this.benchPyFps = document.getElementById('bench-py-fps');
    this.benchPyP50 = document.getElementById('bench-py-p50');
    this.benchPyP95 = document.getElementById('bench-py-p95');
    this.benchOrtFps = document.getElementById('bench-ort-fps');
    this.benchOrtP50 = document.getElementById('bench-ort-p50');
    this.benchOrtP95 = document.getElementById('bench-ort-p95');
    this.benchSpeedupVal = document.getElementById('bench-speedup-val');
    this.benchHwInfo = document.getElementById('bench-hw-info');
  }

  initCalibrator() {
    this.calibrator = new CanvasROICalibrator(this.roiCanvas, (start, end) => {
      this.coordStartVal.textContent = `(${start.x}, ${start.y})`;
      this.coordEndVal.textContent = `(${end.x}, ${end.y})`;
    });
    // Отображение координат по умолчанию
    this.coordStartVal.textContent = '(34, 317)';
    this.coordEndVal.textContent = '(263, 314)';
  }

  bindEvents() {
    // Выбор файла и Drag-and-drop
    this.btnBrowse.addEventListener('click', (e) => {
      e.stopPropagation();
      this.fileInput.click();
    });

    this.dropzone.addEventListener('click', () => this.fileInput.click());

    this.fileInput.addEventListener('change', (e) => {
      if (e.target.files.length > 0) {
        this.onVideoFileSelected(e.target.files[0]);
      }
    });

    ['dragenter', 'dragover'].forEach((name) => {
      this.dropzone.addEventListener(name, (e) => {
        e.preventDefault();
        this.dropzone.classList.add('drag-over');
      });
    });

    ['dragleave', 'drop'].forEach((name) => {
      this.dropzone.addEventListener(name, (e) => {
        e.preventDefault();
        this.dropzone.classList.remove('drag-over');
      });
    });

    this.dropzone.addEventListener('drop', (e) => {
      if (e.dataTransfer.files.length > 0) {
        this.onVideoFileSelected(e.dataTransfer.files[0]);
      }
    });

    // Управление калибровкой
    this.btnStartWithLine.addEventListener('click', () => {
      if (this.selectedVideoFile) {
        this.uploadVideoFile(this.selectedVideoFile, this.calibrator.getCoordinates());
      }
    });

    this.btnCancelCalibration.addEventListener('click', () => {
      this.calibrationSection.style.display = 'none';
      this.uploadSection.style.display = 'block';
      this.selectedVideoFile = null;
      this.fileInput.value = '';
    });

    // Пресеты калибровки
    this.presetDefault.addEventListener('click', () => this.calibrator.setCoordinates(34, 317, 263, 314));
    this.presetHorizontal.addEventListener('click', () => this.calibrator.setCoordinates(222, 156, 366, 183));
    this.presetVertical.addEventListener('click', () => this.calibrator.setCoordinates(290, 80, 290, 260));
    this.presetReset.addEventListener('click', () => this.calibrator.setCoordinates(34, 317, 263, 314));

    // Бенчмарк
    this.btnOpenBenchmark.addEventListener('click', () => this.openBenchmarkModal());
    this.btnCloseBenchmark.addEventListener('click', () => this.closeBenchmarkModal());
    this.btnRunBenchmarkNow.addEventListener('click', () => this.runLiveBenchmark());
    this.benchmarkModal.addEventListener('click', (e) => {
      if (e.target === this.benchmarkModal) this.closeBenchmarkModal();
    });
  }

  async extractClientPreviewFrame(file) {
    return new Promise((resolve, reject) => {
      const objectUrl = URL.createObjectURL(file);
      const tempVideo = document.createElement('video');
      tempVideo.preload = 'auto';
      tempVideo.muted = true;
      tempVideo.playsInline = true;
      tempVideo.src = objectUrl;

      let settled = false;
      const cleanup = () => {
        clearTimeout(timer);
        tempVideo.pause();
        tempVideo.removeAttribute('src');
        tempVideo.load();
        URL.revokeObjectURL(objectUrl);
      };

      const fail = (reason) => {
        if (settled) return;
        settled = true;
        cleanup();
        reject(new Error(reason));
      };

      const timer = setTimeout(() => fail('Client preview timeout'), 2500);

      tempVideo.onerror = () => fail('Browser cannot decode this video codec');
      tempVideo.onloadeddata = () => {
        const targetSec = Number.isFinite(tempVideo.duration) && tempVideo.duration > 1.0 ? 0.5 : 0.0;
        if (targetSec > 0) {
          tempVideo.currentTime = targetSec;
        } else {
          tempVideo.onseeked();
        }
      };

      tempVideo.onseeked = () => {
        if (settled) return;
        if (!tempVideo.videoWidth || !tempVideo.videoHeight) {
          fail('Empty video dimensions');
          return;
        }
        const offscreen = document.createElement('canvas');
        offscreen.width = this.roiCanvas.width;
        offscreen.height = this.roiCanvas.height;
        const octx = offscreen.getContext('2d');
        octx.drawImage(tempVideo, 0, 0, offscreen.width, offscreen.height);

        const img = new Image();
        img.onload = () => {
          if (settled) return;
          settled = true;
          cleanup();
          resolve(img);
        };
        img.onerror = () => fail('Failed to render preview frame');
        img.src = offscreen.toDataURL('image/jpeg', 0.9);
      };
      tempVideo.load();
    });
  }

  async onVideoFileSelected(file) {
    this.selectedVideoFile = file;
    this.uploadSection.style.display = 'none';
    this.calibrationSection.style.display = 'block';

    this.calibrator.setCoordinates(34, 317, 263, 314);
    ToastManager.show('Извлечение первого кадра для калибровки...', 'info');

    // 1. Клиентское извлечение через HTML5 video (без повторной загрузки файла на сервер)
    try {
      const clientImg = await this.extractClientPreviewFrame(file);
      this.calibrator.setFrameImage(clientImg);
      ToastManager.show('Кадр загружен. Настройте линию и нажмите «Запустить обработку»!', 'success');
      return;
    } catch (e) {
      console.warn('Клиентское декодирование недоступно, fallback на серверный /preview-frame:', e);
    }

    // 2. Fallback: серверный экстрактор через OpenCV (для AVI/MKV и неподдерживаемых браузером кодеков)
    const formData = new FormData();
    formData.append('file', file);

    try {
      const res = await fetch('/api/tasks/preview-frame', {
        method: 'POST',
        body: formData,
      });

      if (res.ok) {
        const blob = await res.blob();
        const blobUrl = URL.createObjectURL(blob);
        const img = new Image();
        img.onload = () => {
          this.calibrator.setFrameImage(img);
          URL.revokeObjectURL(blobUrl);
          ToastManager.show('Кадр загружен. Настройте линию и нажмите «Запустить обработку»!', 'success');
        };
        img.src = blobUrl;
      } else {
        const err = await res.json().catch(() => ({}));
        ToastManager.show(err.detail || 'Не удалось извлечь кадр превью', 'error');
      }
    } catch (err) {
      console.error('Ошибка серверного извлечения кадра:', err);
      ToastManager.show('Не удалось извлечь кадр превью', 'error');
    }
  }

  async fetchSystemHealth() {
    try {
      const res = await fetch('/health');
      const data = await res.json();
      if (data.status === 'healthy') {
        const device = data.device.toUpperCase();
        this.statusBadgeText.textContent = `Система онлайн (${device})`;
      }
    } catch (e) {
      this.statusBadgeText.textContent = 'Сервер офлайн';
      this.statusBadgeText.parentElement.style.borderColor = 'var(--accent-rose)';
    }
  }

  async fetchActiveLearningQueue() {
    try {
      const res = await fetch('/api/tasks/active-learning/queue');
      const data = await res.json();
      this.alQueueCount.textContent = data.total_queued || 0;
    } catch (e) {
      console.warn('Ошибка получения очереди Active Learning:', e);
    }
  }

  async uploadVideoFile(file, lineCoords = null) {
    const formData = new FormData();
    formData.append('file', file);

    if (lineCoords) {
      formData.append('line_start_x', lineCoords.startX);
      formData.append('line_start_y', lineCoords.startY);
      formData.append('line_end_x', lineCoords.endX);
      formData.append('line_end_y', lineCoords.endY);
      formData.append('line_ref_width', this.roiCanvas.width);
      formData.append('line_ref_height', this.roiCanvas.height);
    }

    this.calibrationSection.style.display = 'none';
    this.uploadSection.style.display = 'none';
    this.monitorSection.style.display = 'block';
    this.resultsSection.style.display = 'none';

    this.monitorTaskId.textContent = 'Загрузка...';
    this.monitorStatusTag.textContent = 'ЗАГРУЗКА';
    this.progressFill.style.width = '10%';
    this.progressPercentLabel.textContent = 'Загрузка видеофайла на сервер...';

    try {
      const res = await fetch('/api/tasks/upload', {
        method: 'POST',
        body: formData,
      });

      if (!res.ok) {
        const err = await res.json();
        ToastManager.show(err.detail || 'Ошибка загрузки файла', 'error');
        this.uploadSection.style.display = 'block';
        this.monitorSection.style.display = 'none';
        return;
      }

      const task = await res.json();
      this.currentTaskId = task.id;
      this.monitorTaskId.textContent = task.id.substring(0, 8);
      this.monitorStatusTag.textContent = STATUS_LABELS[task.status] || task.status;
      ToastManager.show(`Задача #${task.id.substring(0, 8)} успешно запущена!`, 'success');
      this.connectTaskWebSocket(task.id);
      this.fetchTaskHistory();
    } catch (e) {
      ToastManager.show(`Ошибка загрузки: ${e.message}`, 'error');
      this.uploadSection.style.display = 'block';
      this.monitorSection.style.display = 'none';
    }
  }

  connectTaskWebSocket(taskId) {
    if (this.ws) {
      this.ws.close();
    }

    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${protocol}//${window.location.host}/ws/tasks/${taskId}`;
    this.ws = new WebSocket(wsUrl);

    this.ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        this.handleWebSocketMessage(msg);
      } catch (e) {
        console.error('Ошибка парсинга WebSocket сообщения:', e);
      }
    };

    this.ws.onerror = (e) => console.warn('WebSocket ошибка:', e);
    this.ws.onclose = () => console.log('WebSocket закрыт');
  }

  handleWebSocketMessage(msg) {
    if (msg.event === 'progress') {
      const percent = Math.min(100, (msg.frame_idx / Math.max(1, msg.total_frames)) * 100);
      this.progressFill.style.width = `${percent.toFixed(1)}%`;
      this.progressPercentLabel.textContent = `${percent.toFixed(1)}%`;
      this.kpiBagCount.textContent = msg.bag_count;
      this.kpiAnomaliesCount.textContent = msg.total_anomalies_count ?? (msg.anomalies || []).length;
      this.kpiFps.innerHTML = `${msg.fps.toFixed(1)} <span style="font-size: 1rem; color: var(--text-secondary);">FPS</span>`;
      this.kpiFrames.textContent = `${msg.frame_idx} / ${msg.total_frames}`;

      const remainFrames = msg.total_frames - msg.frame_idx;
      const remainSec = msg.fps > 0 ? (remainFrames / msg.fps) : 0;
      this.progressEtaLabel.textContent = `Осталось примерно: ${Math.ceil(remainSec)} сек`;
      this.monitorStatusTag.textContent = 'ОБРАБОТКА';
    } else if (msg.event === 'completed') {
      this.progressFill.style.width = '100%';
      this.progressPercentLabel.textContent = '100% (Завершено)';
      this.progressEtaLabel.textContent = 'Готово';
      this.monitorStatusTag.textContent = 'ЗАВЕРШЕНО';
      this.monitorStatusTag.className = 'badge-tag badge-info';
      this.monitorStatusTag.style.background = 'rgba(16, 185, 129, 0.2)';
      this.monitorStatusTag.style.color = 'var(--accent-emerald)';

      ToastManager.show('Обработка видео успешно завершена!', 'success');
      this.displayTaskResults(msg.task_id);
      this.fetchTaskHistory();
    } else if (msg.event === 'failed') {
      this.monitorStatusTag.textContent = 'ОШИБКА';
      this.monitorStatusTag.className = 'badge-tag badge-critical';
      this.progressEtaLabel.textContent = `Ошибка: ${msg.error || 'Сбой'}`;
      ToastManager.show(`Задача завершилась с ошибкой: ${msg.error}`, 'error');
      this.fetchTaskHistory();
    }
  }

  async displayTaskResults(taskId) {
    this.currentTaskId = taskId;
    this.resultsSection.style.display = 'block';
    const videoUrl = `/api/tasks/${taskId}/download`;

    window.videoPlayer.loadVideo(videoUrl);

    this.btnDownloadVideo.href = videoUrl;
    if (this.btnExportTrucks) {
      this.btnExportTrucks.href = `/api/tasks/${taskId}/export/trucks.csv`;
    }
    this.btnExportCsv.href = `/api/tasks/${taskId}/export/csv`;
    this.btnExportJson.href = `/api/tasks/${taskId}/export/json`;

    try {
      const res = await fetch(`/api/tasks/${taskId}/analytics`);
      const data = await res.json();
      this.renderTrucksTable(data.truck_batches || []);
      this.renderAnomaliesTable(data.anomalies || [], taskId);
    } catch (e) {
      console.error('Ошибка получения аналитики:', e);
    }

    this.loadCrossingsGallery(taskId);
  }

  async loadCrossingsGallery(taskId) {
    if (!this.crossingsGalleryGrid) return;
    if (this.btnExportCrossingsZip) {
      this.btnExportCrossingsZip.href = `/api/tasks/${taskId}/export/crossings.zip`;
    }

    try {
      const res = await fetch(`/api/tasks/${taskId}/crossings`);
      const crossings = await res.json();
      this.crossingsTotalBadge.textContent = crossings.length;

      if (!crossings || crossings.length === 0) {
        this.crossingsGalleryGrid.innerHTML = `
          <div style="grid-column: 1 / -1; text-align: center; color: var(--text-muted); padding: 30px 0;">
            Нет зафиксированных кадров подсчёта
          </div>
        `;
        return;
      }

      this.crossingsGalleryGrid.innerHTML = crossings.map((c) => {
        const isRev = c.direction === 'REVERSE';
        const badgeClass = isRev ? 'reverse' : '';
        const badgeSign = isRev ? '-' : '+';
        const mins = Math.floor(c.timestamp_sec / 60);
        const secs = (c.timestamp_sec % 60).toFixed(1);
        const timeFmt = `${mins}:${secs < 10 ? '0' : ''}${secs}`;

        return `
          <div class="crossing-card" onclick="window.videoPlayer.seekTo(${c.timestamp_sec})" title="Кликните, чтобы перейти на ${timeFmt}">
            <img class="crossing-card-thumb" src="${c.image_url}" loading="lazy" alt="Кадр #${c.total_count}">
            <div class="crossing-card-body">
              <div class="crossing-card-header">
                <span class="crossing-count-badge ${badgeClass}">${badgeSign}1 (Мешок #${c.total_count})</span>
                <span style="font-size: 0.75rem; color: var(--accent-cyan); font-weight: 600;">⏱ ${timeFmt}</span>
              </div>
              <div class="crossing-meta-text">
                <span>Кадр: #${c.frame_idx}</span>
                <span>Трек ID: ${c.track_id}</span>
              </div>
            </div>
          </div>
        `;
      }).join('');
    } catch (e) {
      console.error('Ошибка загрузки галереи кадров:', e);
    }
  }

  renderTrucksTable(trucks) {
    if (!this.trucksTableBody) return;
    this.trucksTotalBadge.textContent = trucks.length;
    if (trucks.length === 0) {
      this.trucksTableBody.innerHTML = `<tr><td colspan="5" style="text-align: center; color: var(--text-muted);">Нет данных о рейсах</td></tr>`;
      return;
    }

    this.trucksTableBody.innerHTML = trucks.map((t) => {
      const sMin = Math.floor(t.start_time_sec / 60);
      const sSec = Math.floor(t.start_time_sec % 60);
      const eMin = Math.floor(t.end_time_sec / 60);
      const eSec = Math.floor(t.end_time_sec % 60);
      const interval = `${sMin}:${sSec < 10 ? '0' : ''}${sSec} → ${eMin}:${eSec < 10 ? '0' : ''}${eSec}`;

      return `
        <tr onclick="window.videoPlayer.seekTo(${t.start_time_sec})">
          <td style="color: var(--accent-amber); font-weight: 700;">🚚 Машина #${t.truck_id}</td>
          <td style="color: var(--accent-cyan);">⏱ ${interval}</td>
          <td>${t.duration_sec} с</td>
          <td style="color: var(--accent-emerald); font-weight: 700;">${t.loaded_bags_count} шт.</td>
          <td style="color: ${t.stranded_on_belt_count > 0 ? 'var(--accent-rose)' : 'var(--text-muted)'};">${t.stranded_on_belt_count} на ленте</td>
        </tr>
      `;
    }).join('');
  }

  renderAnomaliesTable(anomalies, taskId) {
    this.anomaliesTotalBadge.textContent = anomalies.length;
    if (anomalies.length === 0) {
      this.anomaliesTableBody.innerHTML = `<tr><td colspan="5" style="text-align: center; color: var(--text-muted);">Аномалий не обнаружено &bull; Штатная работа</td></tr>`;
      return;
    }

    this.anomaliesTableBody.innerHTML = anomalies.map((a, idx) => {
      const mins = Math.floor(a.timestamp_sec / 60);
      const secs = (a.timestamp_sec % 60).toFixed(1);
      const timeFormatted = `${mins}:${secs < 10 ? '0' : ''}${secs}`;
      const sevClass = a.severity === 'critical' ? 'badge-critical' : (a.severity === 'warning' ? 'badge-warning' : 'badge-info');
      const typeLabel = ANOMALY_TYPE_LABELS[a.type] || a.type;
      const sevLabel = SEVERITY_LABELS[a.severity] || a.severity;

      return `
        <tr>
          <td style="color: var(--accent-cyan); font-weight: 600;" onclick="window.videoPlayer.seekTo(${a.timestamp_sec})">⏱ ${timeFormatted}</td>
          <td onclick="window.videoPlayer.seekTo(${a.timestamp_sec})"><code>${typeLabel}</code></td>
          <td onclick="window.videoPlayer.seekTo(${a.timestamp_sec})"><span class="badge-tag ${sevClass}">${sevLabel}</span></td>
          <td onclick="window.videoPlayer.seekTo(${a.timestamp_sec})">${escapeHtml(a.description)}</td>
          <td>
            <button class="btn btn-secondary btn-sm" onclick="event.stopPropagation(); window.app.sendToActiveLearning('${taskId}', ${idx}, this)" title="Отправить кадр в очередь Label Studio">
              🏷️ В Label Studio
            </button>
          </td>
        </tr>
      `;
    }).join('');
  }

  async sendToActiveLearning(taskId, anomalyIndex, btnElement) {
    if (!btnElement) return;
    btnElement.disabled = true;
    btnElement.textContent = '⏳ Сохранение...';

    try {
      const res = await fetch(`/api/tasks/${taskId}/anomalies/${anomalyIndex}/feedback`, {
        method: 'POST',
      });
      const data = await res.json();

      if (res.ok) {
        btnElement.textContent = '✓ В очереди';
        btnElement.style.borderColor = 'var(--accent-emerald)';
        btnElement.style.color = 'var(--accent-emerald)';
        ToastManager.show(`Кадр с аномалией добавлен в очередь Label Studio! (Всего в очереди: ${data.total_queued})`, 'success');
        this.fetchActiveLearningQueue();
      } else {
        btnElement.disabled = false;
        btnElement.textContent = '❌ Повторить';
        ToastManager.show(data.detail || 'Ошибка сохранения кадра', 'error');
      }
    } catch (e) {
      btnElement.disabled = false;
      btnElement.textContent = '❌ Повторить';
      ToastManager.show(`Ошибка: ${e.message}`, 'error');
    }
  }

  async fetchTaskHistory() {
    try {
      const res = await fetch('/api/tasks');
      const tasks = await res.json();
      if (tasks.length === 0) {
        this.historyTableBody.innerHTML = `<tr><td colspan="7" style="text-align: center; color: var(--text-muted);">Нет сохранённых задач</td></tr>`;
        return;
      }

      this.historyTableBody.innerHTML = tasks.map((t) => {
        const createdDate = new Date(t.created_at).toLocaleTimeString();
        const statusLabel = STATUS_LABELS[t.status] || t.status;
        const statusClass = t.status === 'COMPLETED' ? 'badge-info' : (t.status === 'FAILED' ? 'badge-critical' : 'badge-warning');
        return `
          <tr>
            <td><code>${t.id.substring(0, 8)}</code></td>
            <td>${escapeHtml(t.filename)}</td>
            <td><span class="badge-tag ${statusClass}">${statusLabel}</span></td>
            <td style="color: var(--accent-emerald); font-weight: 700;">${t.bag_count}</td>
            <td style="color: var(--accent-rose); font-weight: 700;">${t.anomalies_count}</td>
            <td>${createdDate}</td>
            <td>
              ${t.status === 'COMPLETED' ? `<button class="btn btn-secondary" style="padding: 4px 10px; font-size: 0.75rem;" onclick="window.app.displayTaskResults('${t.id}')">Открыть</button>` : '-'}
            </td>
          </tr>
        `;
      }).join('');
    } catch (e) {
      console.error('Ошибка загрузки истории задач:', e);
    }
  }

  openBenchmarkModal() {
    this.benchmarkModal.style.display = 'flex';
    this.runLiveBenchmark();
  }

  closeBenchmarkModal() {
    this.benchmarkModal.style.display = 'none';
  }

  async runLiveBenchmark() {
    this.benchmarkLoading.style.display = 'block';
    this.benchmarkResultsContent.style.display = 'none';

    try {
      const res = await fetch('/api/system/benchmark');
      const data = await res.json();

      const hasPyTorch = Boolean(data.pytorch && data.pytorch.available);
      const hasOrt = Boolean(data.onnxruntime && data.onnxruntime.available);
      const primaryProvider = (hasOrt && data.onnxruntime.providers && data.onnxruntime.providers.length)
        ? data.onnxruntime.providers[0]
        : 'N/A';

      const pyTitle = document.getElementById('bench-py-title');
      const pyStat1 = document.getElementById('bench-py-stat-1');
      const pyStat2 = document.getElementById('bench-py-stat-2');

      if (hasPyTorch) {
        if (pyTitle) pyTitle.textContent = 'PyTorch (Базовый)';
        this.benchPyFps.innerHTML = `${data.pytorch.fps.toFixed(1)} <span style="font-size: 1rem;">FPS</span>`;
        if (pyStat1) pyStat1.innerHTML = `Задержка (p50): <b>${data.pytorch.p50_ms.toFixed(2)} мс</b>`;
        if (pyStat2) pyStat2.innerHTML = `Задержка (p95): <b>${data.pytorch.p95_ms.toFixed(2)} мс</b>`;
      } else {
        if (pyTitle) pyTitle.textContent = 'Production Runtime';
        this.benchPyFps.innerHTML = '<span style="font-size: 1.05rem;">ONNX-only</span>';
        if (pyStat1) {
          pyStat1.innerHTML = `Модель: <b>${hasOrt ? `${data.onnxruntime.model_size_mb} МБ (ONNX)` : '—'}</b>`;
        }
        if (pyStat2) {
          pyStat2.innerHTML = `Провайдер: <b>${escapeHtml(primaryProvider)}</b>`;
        }
      }

      if (hasOrt) {
        this.benchOrtFps.innerHTML = `${data.onnxruntime.fps.toFixed(1)} <span style="font-size: 1rem;">FPS</span>`;
        this.benchOrtP50.textContent = `${data.onnxruntime.p50_ms.toFixed(2)} мс`;
        this.benchOrtP95.textContent = `${data.onnxruntime.p95_ms.toFixed(2)} мс`;
      } else {
        this.benchOrtFps.textContent = 'Н/Д';
        this.benchOrtP50.textContent = '—';
        this.benchOrtP95.textContent = '—';
      }

      const bannerEl = document.getElementById('bench-speedup-banner');
      if (hasPyTorch && hasOrt && data.speedup_factor && data.speedup_factor !== 'N/A') {
        if (bannerEl) {
          bannerEl.innerHTML = `Фактор ускорения: <b id="bench-speedup-val">${escapeHtml(data.speedup_factor)}</b> прирост производительности`;
        }
      } else if (hasOrt && bannerEl) {
        bannerEl.innerHTML = `Production ONNX-only (${escapeHtml(primaryProvider)}): <b>${data.onnxruntime.fps.toFixed(1)} FPS</b> &bull; mean ${data.onnxruntime.mean_ms.toFixed(2)} мс &bull; p99 ${data.onnxruntime.p99_ms.toFixed(2)} мс`;
      } else if (bannerEl) {
        bannerEl.textContent = 'ONNX Runtime недоступен';
      }

      const providers = (hasOrt && data.onnxruntime.providers && data.onnxruntime.providers.length)
        ? ` | ORT: ${data.onnxruntime.providers.join(', ')}`
        : '';
      this.benchHwInfo.textContent = `Оборудование: ${data.hardware.device.toUpperCase()} (${data.hardware.gpu_name && data.hardware.gpu_name !== 'N/A' ? data.hardware.gpu_name : data.hardware.processor}) | Разрешение: ${data.input_resolution}${providers}`;

      this.benchmarkLoading.style.display = 'none';
      this.benchmarkResultsContent.style.display = 'block';
    } catch (e) {
      this.benchmarkLoading.style.display = 'none';
      ToastManager.show(`Ошибка бенчмарка: ${e.message}`, 'error');
    }
  }
}

document.addEventListener('DOMContentLoaded', () => {
  window.app = new AppController();
});
