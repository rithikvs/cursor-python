import time
from dataclasses import dataclass, field
from typing import Tuple, Deque, List, Optional
from collections import deque
import math
import os
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python_tasks
from mediapipe.tasks.python import vision as mp_vision_tasks
import numpy as np
import pyautogui


pyautogui.FAILSAFE = False


@dataclass
class SmoothingConfig:
    history: int = 5


@dataclass
class GestureThresholds:
    click_distance: float = 0.04
    drag_distance: float = 0.03
    scroll_sensitivity: int = 40


@dataclass
class CalibrationConfig:
    frame_reduction: int = 100


@dataclass
class CursorState:
    smooth_points: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=5))
    dragging: bool = False
    last_scroll_y: float = 0.0


class HandCursorController:
    def __init__(
        self,
        smoothing: SmoothingConfig = SmoothingConfig(),
        thresholds: GestureThresholds = GestureThresholds(),
        calibration: CalibrationConfig = CalibrationConfig(),
        camera_index: int = 0,
    ) -> None:
        self.smoothing = smoothing
        self.thresholds = thresholds
        self.calibration = calibration
        self.camera_index = camera_index

        self.cap = cv2.VideoCapture(self.camera_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        self.screen_width, self.screen_height = pyautogui.size()

        # MediaPipe Hand Landmarker (Tasks API, works with mediapipe>=0.10.x)
        self.hand_landmarker: Optional[mp_vision_tasks.HandLandmarker] = None
        self._init_hand_landmarker()

        self.state = CursorState(
            smooth_points=deque(maxlen=self.smoothing.history),
            dragging=False,
            last_scroll_y=0.0,
        )

        self.prev_time = 0.0

    # ---------------------------
    # MediaPipe Hand Landmarker setup
    # ---------------------------

    def _get_model_path(self) -> str:
        """
        Ensure the hand landmarker model exists locally, downloading if needed.
        """
        model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, "hand_landmarker.task")

        if not os.path.exists(model_path):
            url = (
                "https://storage.googleapis.com/mediapipe-models/"
                "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
            )
            print("Downloading MediaPipe hand_landmarker model...")
            urllib.request.urlretrieve(url, model_path)
            print("Model downloaded to:", model_path)

        return model_path

    def _init_hand_landmarker(self) -> None:
        """
        Initialize the MediaPipe Tasks HandLandmarker in VIDEO mode.
        """
        model_path = self._get_model_path()
        base_options = mp_python_tasks.BaseOptions(model_asset_path=model_path)
        options = mp_vision_tasks.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision_tasks.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.7,
            min_tracking_confidence=0.7,
        )
        self.hand_landmarker = mp_vision_tasks.HandLandmarker.create_from_options(options)

    def _landmark_to_pixel(
        self, lm, frame_width: int, frame_height: int
    ) -> Tuple[int, int]:
        return int(lm.x * frame_width), int(lm.y * frame_height)

    def _distance(self, a, b) -> float:
        return math.dist((a.x, a.y), (b.x, b.y))

    def _smooth_point(self, x: float, y: float) -> Tuple[float, float]:
        self.state.smooth_points.append((x, y))
        xs, ys = zip(*self.state.smooth_points)
        return float(sum(xs) / len(xs)), float(sum(ys) / len(ys))

    def _map_to_screen(
        self, x: float, y: float, frame_width: int, frame_height: int
    ) -> Tuple[int, int]:
        margin = self.calibration.frame_reduction
        x_clamped = np.clip(x, margin, frame_width - margin)
        y_clamped = np.clip(y, margin, frame_height - margin)

        screen_x = np.interp(
            x_clamped, (margin, frame_width - margin), (0, self.screen_width)
        )
        screen_y = np.interp(
            y_clamped, (margin, frame_height - margin), (0, self.screen_height)
        )

        return int(screen_x), int(screen_y)

    def _fingers_up(self, hand_landmarks) -> List[bool]:
        # hand_landmarks is a list of 21 normalized landmarks
        lm = hand_landmarks
        fingers = [False] * 5
        # Landmark index mapping (same as legacy API):
        # 4: thumb tip, 3: thumb ip
        # 8: index tip, 6: index pip
        # 12: middle tip, 10: middle pip
        # 16: ring tip, 14: ring pip
        # 20: pinky tip, 18: pinky pip
        fingers[0] = lm[4].x < lm[3].x
        fingers[1] = lm[8].y < lm[6].y
        fingers[2] = lm[12].y < lm[10].y
        fingers[3] = lm[16].y < lm[14].y
        fingers[4] = lm[20].y < lm[18].y
        return fingers

    def _handle_clicks(self, lm, fingers_up: List[bool]) -> None:
        thumb_tip = lm[4]
        index_tip = lm[8]
        middle_tip = lm[12]

        thumb_index_dist = self._distance(thumb_tip, index_tip)
        index_middle_dist = self._distance(index_tip, middle_tip)

        if thumb_index_dist < self.thresholds.click_distance and not self.state.dragging:
            pyautogui.click(button="left")
            time.sleep(0.1)

        if index_middle_dist < self.thresholds.click_distance:
            pyautogui.click(button="right")
            time.sleep(0.1)

    def _handle_drag(self, lm) -> None:
        thumb_tip = lm[4]
        index_tip = lm[8]
        distance_thumb_index = self._distance(thumb_tip, index_tip)

        if not self.state.dragging and distance_thumb_index < self.thresholds.drag_distance:
            self.state.dragging = True
            pyautogui.mouseDown(button="left")

        elif self.state.dragging and distance_thumb_index >= self.thresholds.drag_distance * 1.3:
            self.state.dragging = False
            pyautogui.mouseUp(button="left")

    def _handle_scroll(self, lm, frame_height: int) -> None:
        index_tip = lm[8]
        middle_tip = lm[12]

        scroll_area_top = 0.3
        scroll_area_bottom = 0.7

        if (
            scroll_area_top < index_tip.y < scroll_area_bottom
            and scroll_area_top < middle_tip.y < scroll_area_bottom
        ):
            current_y = (index_tip.y + middle_tip.y) / 2.0
            if self.state.last_scroll_y == 0.0:
                self.state.last_scroll_y = current_y
                return

            dy = current_y - self.state.last_scroll_y
            scroll_amount = int(-dy * self.thresholds.scroll_sensitivity * frame_height)

            if scroll_amount != 0:
                pyautogui.scroll(scroll_amount)
                self.state.last_scroll_y = current_y
        else:
            self.state.last_scroll_y = 0.0

    def _draw_info(
        self,
        frame,
        fps: float,
        frame_width: int,
        frame_height: int,
        hand_landmarks,
    ) -> None:
        margin = self.calibration.frame_reduction
        cv2.rectangle(
            frame,
            (margin, margin),
            (frame_width - margin, frame_height - margin),
            (255, 0, 255),
            2,
        )

        # Draw landmarks if present (simple circles and lines)
        if hand_landmarks:
            # Simple skeleton connections (based on MediaPipe Hands topology)
            connections = [
                (0, 1), (1, 2), (2, 3), (3, 4),      # Thumb
                (0, 5), (5, 6), (6, 7), (7, 8),      # Index
                (0, 9), (9, 10), (10, 11), (11, 12), # Middle
                (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
                (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
            ]
            for idx, lm in enumerate(hand_landmarks):
                cx, cy = int(lm.x * frame_width), int(lm.y * frame_height)
                cv2.circle(frame, (cx, cy), 4, (0, 255, 0), cv2.FILLED)
            for start, end in connections:
                x1, y1 = int(hand_landmarks[start].x * frame_width), int(
                    hand_landmarks[start].y * frame_height
                )
                x2, y2 = int(hand_landmarks[end].x * frame_width), int(
                    hand_landmarks[end].y * frame_height
                )
                cv2.line(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

        cv2.putText(
            frame,
            f"FPS: {int(fps)}",
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )

        y0 = 70
        dy = 25
        instructions = [
            "Controls:",
            "Move: Index finger",
            "Left click: Thumb + Index pinch",
            "Right click: Index + Middle pinch",
            "Drag: Hold Thumb + Index pinch",
            "Scroll: Move Index+Middle vertically in center",
            "Quit: Press 'q'",
        ]
        for i, text in enumerate(instructions):
            cv2.putText(
                frame,
                text,
                (10, y0 + i * dy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1,
            )

    def run(self) -> None:
        if not self.cap.isOpened():
            raise RuntimeError("Unable to access webcam. Check camera index and permissions.")

        if self.hand_landmarker is None:
            raise RuntimeError("Hand landmarker is not initialized.")

        frame_timestamp_ms = 0

        while True:
            success, frame = self.cap.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)
            frame_height, frame_width, _ = frame.shape
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=frame_rgb,
            )

            # Use VIDEO mode API; timestamp must be monotonically increasing
            frame_timestamp_ms += 33  # ~30 FPS assumption
            result = self.hand_landmarker.detect_for_video(mp_image, frame_timestamp_ms)

            current_hand_landmarks = None

            if result and result.hand_landmarks:
                current_hand_landmarks = result.hand_landmarks[0]
                lm = current_hand_landmarks

                index_tip = lm[8]
                ix_pixel, iy_pixel = self._landmark_to_pixel(index_tip, frame_width, frame_height)

                smooth_x, smooth_y = self._smooth_point(ix_pixel, iy_pixel)
                screen_x, screen_y = self._map_to_screen(
                    smooth_x, smooth_y, frame_width, frame_height
                )
                pyautogui.moveTo(screen_x, screen_y, duration=0)

                fingers_up = self._fingers_up(hand_landmarks)

                self._handle_clicks(lm, fingers_up)
                self._handle_drag(lm)
                self._handle_scroll(lm, frame_height)

                cv2.circle(
                    frame,
                    (ix_pixel, iy_pixel),
                    10,
                    (0, 255, 255),
                    cv2.FILLED,
                )

                active_x, active_y = self._map_to_screen(
                    smooth_x, smooth_y, frame_width, frame_height
                )
                cursor_x = int(
                    np.interp(
                        active_x,
                        (0, self.screen_width),
                        (self.calibration.frame_reduction, frame_width - self.calibration.frame_reduction),
                    )
                )
                cursor_y = int(
                    np.interp(
                        active_y,
                        (0, self.screen_height),
                        (self.calibration.frame_reduction, frame_height - self.calibration.frame_reduction),
                    )
                )
                cv2.circle(frame, (cursor_x, cursor_y), 10, (255, 255, 0), 2)
            else:
                self.state.smooth_points.clear()

            current_time = time.time()
            fps = 1 / (current_time - self.prev_time) if self.prev_time != 0 else 0.0
            self.prev_time = current_time

            self._draw_info(
                frame,
                fps,
                frame_width,
                frame_height,
                current_hand_landmarks,
            )

            cv2.imshow("Hand Gesture Mouse Control", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        self.cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    controller = HandCursorController()
    controller.run()


if __name__ == "__main__":
    main()

