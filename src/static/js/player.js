/**
 * Result video player and anomaly sync controller
 */
class VideoAnomalyPlayer {
  constructor(videoElementId) {
    this.video = document.getElementById(videoElementId);
    this.currentAnomalies = [];
  }

  loadVideo(videoUrl) {
    if (!this.video) return;
    this.video.src = videoUrl;
    this.video.load();
  }

  seekTo(seconds) {
    if (!this.video) return;
    this.video.currentTime = Math.max(0, seconds - 0.5); // 0.5s pre-roll
    this.video.play().catch(() => {});
  }

  setAnomalies(anomalies) {
    this.currentAnomalies = anomalies;
  }
}

window.videoPlayer = new VideoAnomalyPlayer('result-video-player');
