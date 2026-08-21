"""ByteTrack multi-object tracker implementation with Kalman filter state estimation."""

import numpy as np

from src.cv.base import BaseTracker, Detection, Track


def calculate_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Calculate IoU matrix between two sets of boxes [[x1, y1, x2, y2], ...]."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)

    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])

    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])  # [N, M, 2]
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])  # [N, M, 2]

    wh = np.clip(rb - lt, a_min=0, a_max=None)  # [N, M, 2]
    intersection = wh[:, :, 0] * wh[:, :, 1]

    union = area1[:, None] + area2[None, :] - intersection
    return np.where(union > 0, intersection / union, 0.0).astype(np.float32)


class SimpleKalmanFilter:
    """Constant velocity Kalman Filter for 2D bounding box tracking [cx, cy, a, h]."""

    def __init__(self, bbox: tuple[float, float, float, float]) -> None:
        x1, y1, x2, y2 = bbox
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)
        cx = x1 + w / 2.0
        cy = y1 + h / 2.0
        a = w / h

        # State vector: [cx, cy, a, h, v_cx, v_cy, v_a, v_h]
        self.state = np.array([cx, cy, a, h, 0, 0, 0, 0], dtype=np.float32)
        self.covariance = np.eye(8, dtype=np.float32) * 10.0

    def predict(self) -> tuple[float, float, float, float]:
        """Predict next state."""
        # F state transition matrix
        self.state[0] += self.state[4]
        self.state[1] += self.state[5]
        self.state[2] += self.state[6]
        self.state[3] += self.state[7]
        self.covariance += np.eye(8, dtype=np.float32) * 1.0

        cx, cy, a, h = self.state[0], self.state[1], self.state[2], self.state[3]
        w = a * h
        return (cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)

    def update(self, bbox: tuple[float, float, float, float]) -> None:
        """Update Kalman filter state with new observed bounding box."""
        x1, y1, x2, y2 = bbox
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)
        cx = x1 + w / 2.0
        cy = y1 + h / 2.0
        a = w / h

        measurement = np.array([cx, cy, a, h], dtype=np.float32)
        error = measurement - self.state[:4]

        # Simple gain update
        gain = 0.6
        self.state[:4] += gain * error
        self.state[4:] += (gain * 0.5) * error


class ByteTrackTracker(BaseTracker):
    """High-performance ByteTrack object tracker using two-stage IoU and Kalman filtering."""

    def __init__(
        self,
        high_thresh: float = 0.40,
        low_thresh: float = 0.15,
        match_thresh: float = 0.70,
        max_time_lost: int = 15,
        constrain_entry_zone: bool = False,
        line_zone_y_min: int = 130,
        line_zone_y_max: int = 210,
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.match_thresh = match_thresh
        self.max_time_lost = max_time_lost
        self.constrain_entry_zone = constrain_entry_zone
        # Y-range of the counting line zone — new tracks spawned inside this
        # horizontal band are blocked to prevent phantom counts when the conveyor
        # reverses and bags suddenly appear near the line.
        self.line_zone_y_min = line_zone_y_min
        self.line_zone_y_max = line_zone_y_max

        self._next_id: int = 1
        self._seq_id_counter: int = 1
        self.track_to_seq_id: dict[int, int] = {}
        self.tracks: list[Track] = []
        self.kalman_filters: dict[int, SimpleKalmanFilter] = {}

    def update(self, detections: list[Detection], frame_shape: tuple[int, int]) -> list[Track]:
        """Update tracker with frame detections using ByteTrack two-stage association."""
        # 1. Predict all active track positions
        for track in self.tracks:
            kf = self.kalman_filters.get(track.track_id)
            if kf is not None:
                px1, py1, px2, py2 = kf.predict()
                track.x1, track.y1, track.x2, track.y2 = px1, py1, px2, py2

        # 2. Split detections into high-score and low-score batches
        high_dets = [d for d in detections if d.confidence >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d.confidence < self.high_thresh]

        unmatched_tracks = list(range(len(self.tracks)))
        unmatched_high_dets = list(range(len(high_dets)))

        # Stage 1: Associate high confidence detections with active tracks
        if self.tracks and high_dets:
            track_boxes = np.array(
                [[t.x1, t.y1, t.x2, t.y2] for t in self.tracks], dtype=np.float32
            )
            det_boxes = np.array([[d.x1, d.y1, d.x2, d.y2] for d in high_dets], dtype=np.float32)
            iou_mat = calculate_iou_matrix(track_boxes, det_boxes)

            t_centers = np.array([t.center for t in self.tracks], dtype=np.float32)
            d_centers = np.array([d.center for d in high_dets], dtype=np.float32)
            dist_mat = np.linalg.norm(t_centers[:, None, :] - d_centers[None, :, :], axis=2)

            for t_idx in range(len(self.tracks)):
                track = self.tracks[t_idx]
                best_d = -1
                best_iou = 1.0 - self.match_thresh
                # Give established tracks a larger search radius so they survive
                # direction reversals where the Kalman prediction overshoots.
                iou_dist_limit = 80.0 if track.age >= 6 else 55.0
                for d_idx in unmatched_high_dets:
                    if dist_mat[t_idx, d_idx] < iou_dist_limit and iou_mat[t_idx, d_idx] > best_iou:
                        best_iou = iou_mat[t_idx, d_idx]
                        best_d = d_idx

                # Distance fallback for fast moving / reversing bags
                if best_d == -1:
                    fallback_limit = 60.0 if track.age >= 6 else 45.0
                    min_dist = fallback_limit
                    for d_idx in unmatched_high_dets:
                        dist = float(dist_mat[t_idx, d_idx])
                        if dist < min_dist:
                            min_dist = dist
                            best_d = d_idx

                if best_d != -1:
                    unmatched_tracks.remove(t_idx)
                    unmatched_high_dets.remove(best_d)
                    det = high_dets[best_d]
                    self._update_track(track, det)

        # Stage 2: Associate remaining tracks with low confidence detections
        if unmatched_tracks and low_dets:
            remain_track_boxes = np.array(
                [
                    [self.tracks[i].x1, self.tracks[i].y1, self.tracks[i].x2, self.tracks[i].y2]
                    for i in unmatched_tracks
                ],
                dtype=np.float32,
            )
            low_det_boxes = np.array([[d.x1, d.y1, d.x2, d.y2] for d in low_dets], dtype=np.float32)
            iou_mat_low = calculate_iou_matrix(remain_track_boxes, low_det_boxes)

            matched_r_tracks: list[int] = []
            for r_idx, t_idx in enumerate(unmatched_tracks):
                track = self.tracks[t_idx]
                best_l = -1
                best_iou = 0.25
                for l_idx in range(len(low_dets)):
                    if iou_mat_low[r_idx, l_idx] > best_iou:
                        best_iou = iou_mat_low[r_idx, l_idx]
                        best_l = l_idx

                if best_l != -1:
                    matched_r_tracks.append(t_idx)
                    det = low_dets[best_l]
                    self._update_track(track, det)

            for t_idx in matched_r_tracks:
                unmatched_tracks.remove(t_idx)

        # Stage 3: Memory Re-identification for recently lost tracks
        # Use a tighter radius (30px) to avoid resurrecting the wrong track.
        for d_idx in list(unmatched_high_dets):
            det = high_dets[d_idx]
            best_lost_idx = -1
            min_lost_dist = 30.0  # tightened from 50px
            for t_idx in unmatched_tracks:
                track = self.tracks[t_idx]
                if track.time_since_update > 0:
                    dist = float(np.linalg.norm(np.array(track.center) - np.array(det.center)))
                    if dist < min_lost_dist:
                        min_lost_dist = dist
                        best_lost_idx = t_idx

            if best_lost_idx != -1:
                unmatched_high_dets.remove(d_idx)
                unmatched_tracks.remove(best_lost_idx)
                self._update_track(self.tracks[best_lost_idx], det)

        # 4. Create new tracks from unassociated high-confidence detections
        for d_idx in unmatched_high_dets:
            det = high_dets[d_idx]
            # Valid bag bounding box checks (non-zero area, reasonable size)
            if det.area >= 1200.0 and det.confidence >= 0.50:
                self._create_new_track(det)

        # 5. Increment lost counter for unmatched tracks and purge dead/exited tracks
        surviving_tracks: list[Track] = []
        for t_idx, track in enumerate(self.tracks):
            if t_idx in unmatched_tracks:
                track.time_since_update += 1

            if (
                track.time_since_update <= self.max_time_lost
                and track.y2 >= 45.0
                and track.y1 <= 360.0
            ):
                surviving_tracks.append(track)
            else:
                self.kalman_filters.pop(track.track_id, None)

        self.tracks = surviving_tracks
        # Return currently confirmed and active tracks
        return [t for t in self.tracks if t.time_since_update == 0]

    def get_seq_id(self, internal_track_id: int) -> int:
        """Get monotonic sequential bag number for a track."""
        return self.track_to_seq_id.get(internal_track_id, internal_track_id)

    def _update_track(self, track: Track, det: Detection) -> None:
        """Update track with matched detection."""
        track.x1 = det.x1
        track.y1 = det.y1
        track.x2 = det.x2
        track.y2 = det.y2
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
        """Instantiate new track from unmatched high-confidence detection."""
        tid = self._next_id
        self._next_id += 1

        seq_id = self._seq_id_counter
        self._seq_id_counter += 1
        self.track_to_seq_id[tid] = seq_id

        track = Track(
            track_id=tid,
            x1=det.x1,
            y1=det.y1,
            x2=det.x2,
            y2=det.y2,
            confidence=det.confidence,
            class_id=det.class_id,
            class_name=det.class_name,
            age=1,
            time_since_update=0,
            history=[det.center],
        )
        self.kalman_filters[tid] = SimpleKalmanFilter(det.bbox)
        self.tracks.append(track)
        return track

    def _greedy_match(self, iou_matrix: np.ndarray, max_cost: float) -> tuple[list[int], list[int]]:
        """Greedy bipartite matching based on IoU matrix."""
        if iou_matrix.size == 0:
            return [], []

        matched_tracks: list[int] = []
        matched_dets: list[int] = []

        cost_matrix = 1.0 - iou_matrix
        rows, cols = cost_matrix.shape

        while True:
            min_val = np.min(cost_matrix)
            if min_val > max_cost:
                break

            r, c = np.unravel_index(np.argmin(cost_matrix), cost_matrix.shape)
            matched_tracks.append(int(r))
            matched_dets.append(int(c))

            cost_matrix[r, :] = 1e5
            cost_matrix[:, c] = 1e5

            if len(matched_tracks) == min(rows, cols):
                break

        return matched_tracks, matched_dets

    def reset(self) -> None:
        """Reset tracker state."""
        self._next_id = 1
        self.tracks.clear()
        self.kalman_filters.clear()
