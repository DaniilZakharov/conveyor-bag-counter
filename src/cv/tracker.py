"""ByteTrack multi-object tracker with a simplified constant-velocity Kalman filter."""

import math

import numpy as np
import numpy.typing as npt

from src.cv.base import BaseTracker, Detection, Track

FloatArray = npt.NDArray[np.float32]
BBox = tuple[float, float, float, float]
_REF_HEIGHT = 360.0
_REF_WIDTH = 640.0
_REF_DIAG = math.hypot(_REF_WIDTH, _REF_HEIGHT)


def calculate_iou_matrix(boxes1: FloatArray, boxes2: FloatArray) -> FloatArray:
    """IoU matrix between two sets of [x1, y1, x2, y2] boxes."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = np.clip(rb - lt, a_min=0, a_max=None)
    intersection = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - intersection
    return np.where(union > 0, intersection / union, 0.0).astype(np.float32)


def _boxes(items: list[Track] | list[Detection]) -> FloatArray:
    return np.array([[i.x1, i.y1, i.x2, i.y2] for i in items], dtype=np.float32)


def _to_cxcyah(bbox: BBox) -> FloatArray:
    x1, y1, x2, y2 = bbox
    w, h = max(1.0, x2 - x1), max(1.0, y2 - y1)
    return np.array([x1 + w / 2.0, y1 + h / 2.0, w / h, h], dtype=np.float32)


class SimpleKalmanFilter:
    """Constant-velocity filter over [cx, cy, a, h] with a fixed-gain update."""

    def __init__(self, bbox: BBox) -> None:
        self.state = np.concatenate([_to_cxcyah(bbox), np.zeros(4, dtype=np.float32)])

    def predict(self) -> BBox:
        """Advance state by one frame and return predicted (x1, y1, x2, y2)."""
        self.state[:4] += self.state[4:]
        self.state[2] = max(0.1, float(self.state[2]))
        self.state[3] = max(1.0, float(self.state[3]))
        cx, cy, a, h = (float(v) for v in self.state[:4])
        w = a * h
        return (cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)

    def update(self, bbox: BBox, gain: float = 0.6) -> None:
        """Blend observed box into position and velocity."""
        error = _to_cxcyah(bbox) - self.state[:4]
        self.state[:4] += gain * error
        self.state[4:] += (gain * 0.5) * error


class ByteTrackTracker(BaseTracker):
    """Two-stage ByteTrack association (high/low confidence) plus short-range re-identification."""

    def __init__(
        self,
        high_thresh: float = 0.40,
        low_thresh: float = 0.15,
        match_thresh: float = 0.70,
        max_time_lost: int = 15,
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.match_thresh = match_thresh
        self.max_time_lost = max_time_lost

        self._next_id = 1
        self._seq_id_counter = 1
        self.track_to_seq_id: dict[int, int] = {}
        self.tracks: list[Track] = []
        self.kalman_filters: dict[int, SimpleKalmanFilter] = {}

    def update(self, detections: list[Detection], frame_shape: tuple[int, int]) -> list[Track]:
        """Associate detections with tracks and return tracks updated in this frame."""
        frame_h = float(frame_shape[0]) if frame_shape[0] > 0 else _REF_HEIGHT
        frame_w = float(frame_shape[1]) if frame_shape[1] > 0 else _REF_WIDTH
        dist_scale = math.hypot(frame_w, frame_h) / _REF_DIAG
        area_scale = (frame_h * frame_w) / (_REF_HEIGHT * _REF_WIDTH)
        min_det_area = max(300.0, 1200.0 * area_scale)

        for track in self.tracks:
            kf = self.kalman_filters.get(track.track_id)
            if kf is not None:
                track.x1, track.y1, track.x2, track.y2 = kf.predict()

        high_dets = [d for d in detections if d.confidence >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d.confidence < self.high_thresh]
        unmatched_tracks = list(range(len(self.tracks)))
        unmatched_high = list(range(len(high_dets)))

        # Stage 1: high-confidence detections, IoU within a distance gate, then distance fallback.
        if self.tracks and high_dets:
            iou_mat = calculate_iou_matrix(_boxes(self.tracks), _boxes(high_dets))
            t_centers = np.array([t.center for t in self.tracks], dtype=np.float32)
            d_centers = np.array([d.center for d in high_dets], dtype=np.float32)
            dist_mat = np.linalg.norm(t_centers[:, None, :] - d_centers[None, :, :], axis=2)

            for t_idx, track in enumerate(self.tracks):
                # Established tracks get a larger radius to survive direction reversals
                # where the Kalman prediction overshoots.
                mature = track.age >= 6
                iou_dist_limit = (80.0 if mature else 55.0) * dist_scale
                best_d, best_iou = -1, 1.0 - self.match_thresh
                for d_idx in unmatched_high:
                    if dist_mat[t_idx, d_idx] < iou_dist_limit and iou_mat[t_idx, d_idx] > best_iou:
                        best_iou, best_d = iou_mat[t_idx, d_idx], d_idx
                if best_d == -1:
                    min_dist = (60.0 if mature else 45.0) * dist_scale
                    for d_idx in unmatched_high:
                        if dist_mat[t_idx, d_idx] < min_dist:
                            min_dist, best_d = float(dist_mat[t_idx, d_idx]), d_idx
                if best_d != -1:
                    unmatched_tracks.remove(t_idx)
                    unmatched_high.remove(best_d)
                    self._update_track(track, high_dets[best_d])

        # Stage 2: remaining tracks vs low-confidence detections (1-to-1 greedy IoU).
        if unmatched_tracks and low_dets:
            remain = list(unmatched_tracks)
            iou_low = calculate_iou_matrix(
                _boxes([self.tracks[i] for i in remain]), _boxes(low_dets)
            )
            pairs = [
                (float(iou_low[r_idx, l_idx]), r_idx, l_idx)
                for r_idx in range(len(remain))
                for l_idx in range(len(low_dets))
                if iou_low[r_idx, l_idx] > 0.25
            ]
            pairs.sort(key=lambda item: item[0], reverse=True)
            matched_r: set[int] = set()
            used_low: set[int] = set()
            for _, r_idx, l_idx in pairs:
                if r_idx in matched_r or l_idx in used_low:
                    continue
                t_idx = remain[r_idx]
                self._update_track(self.tracks[t_idx], low_dets[l_idx])
                unmatched_tracks.remove(t_idx)
                matched_r.add(r_idx)
                used_low.add(l_idx)

        # Stage 3: re-identify recently lost tracks within a scaled short-range radius.
        reid_radius = 30.0 * dist_scale
        for d_idx in list(unmatched_high):
            det = high_dets[d_idx]
            best_lost, min_dist = -1, reid_radius
            for t_idx in unmatched_tracks:
                track = self.tracks[t_idx]
                if track.time_since_update > 0:
                    dist = float(np.hypot(*np.subtract(track.center, det.center)))
                    if dist < min_dist:
                        min_dist, best_lost = dist, t_idx
            if best_lost != -1:
                unmatched_high.remove(d_idx)
                unmatched_tracks.remove(best_lost)
                self._update_track(self.tracks[best_lost], det)

        for d_idx in unmatched_high:
            det = high_dets[d_idx]
            if det.area >= min_det_area and det.confidence >= self.high_thresh:
                self._create_new_track(det)

        # Age unmatched tracks; drop lost ones and those completely outside the frame.
        surviving: list[Track] = []
        for t_idx, track in enumerate(self.tracks):
            if t_idx in unmatched_tracks:
                track.time_since_update += 1
            if (
                track.time_since_update <= self.max_time_lost
                and track.y2 >= 0.0
                and track.y1 <= frame_h
                and track.x2 >= 0.0
                and track.x1 <= frame_w
            ):
                surviving.append(track)
            else:
                self.kalman_filters.pop(track.track_id, None)
        self.tracks = surviving
        return [t for t in self.tracks if t.time_since_update == 0]

    def _update_track(self, track: Track, det: Detection) -> None:
        track.x1, track.y1, track.x2, track.y2 = det.bbox
        track.confidence = det.confidence
        track.age += 1
        track.time_since_update = 0
        track.history.append(track.center)
        if len(track.history) > 60:
            track.history.pop(0)
        kf = self.kalman_filters.get(track.track_id)
        if kf is not None:
            kf.update(det.bbox)

    def _create_new_track(self, det: Detection) -> Track:
        tid, self._next_id = self._next_id, self._next_id + 1
        self.track_to_seq_id[tid] = self._seq_id_counter
        self._seq_id_counter += 1
        track = Track(
            track_id=tid,
            x1=det.x1,
            y1=det.y1,
            x2=det.x2,
            y2=det.y2,
            confidence=det.confidence,
            class_id=det.class_id,
            class_name=det.class_name,
            history=[det.center],
        )
        self.kalman_filters[tid] = SimpleKalmanFilter(det.bbox)
        self.tracks.append(track)
        return track

    def reset(self) -> None:
        """Reset tracker state, including sequential bag numbering."""
        self._next_id = 1
        self._seq_id_counter = 1
        self.track_to_seq_id.clear()
        self.tracks.clear()
        self.kalman_filters.clear()
