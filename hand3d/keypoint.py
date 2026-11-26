"""MediaPipe Hands 关键点检测封装。

技术要点（面试常问）:
  1. 两阶段架构: 手掌检测(blaze palm, 旋转不变) → 手部区域裁剪旋转 →
     21 关键点回归。检测每帧跑一次 + 跟踪，比直接回归全图关键点快且稳。
  2. 输出坐标: 归一化坐标 (x/W, y/H, z)，z 是以手腕为原点的相对深度
     （不是真实尺度！）—— 这就是为什么必须自己做 PnP 拿真实 3D。
  3. 调用入口: 优先用新的 Tasks API (HandLandmarker)；
     旧 solutions API 在 0.10.x 仍可用，兼容性更好，这里做双路径。
  4. 注意 static_image_mode=False 时内部有跨帧跟踪，配合我们的时序滤波。
"""

import numpy as np

try:
    import mediapipe as mp
    _HAS_MP = True
except ImportError:  # 未安装时模块仍可导入，只是不能实例化
    _HAS_MP = False


class HandKeypointDetector:
    """MediaPipe Hands 封装: BGR 帧 → 21×2 像素坐标 + 置信度。"""

    def __init__(self, max_hands=1, min_det_conf=0.6, min_track_conf=0.5):
        if not _HAS_MP:
            raise ImportError(
                "mediapipe 未安装。本机验证几何链路不需要它；"
                "实时 Demo 请在 Python 3.10-3.12 环境: pip install mediapipe"
            )
        self.max_hands = max_hands
        self.last_world = None  # 最近一帧的 21 点手部局部 3D（mm），无手时为 None
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=min_det_conf,
            min_tracking_confidence=min_track_conf,
        )

    def detect(self, frame_bgr):
        """检测一帧。

        Returns:
            (points2d, scores): (21, 2) 像素坐标 float64、
            (21,) 每点置信度；无手时返回 (None, 0.0)
        """
        import cv2
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self._hands.process(rgb)
        if not res.multi_hand_landmarks:
            self.last_world = None
            return None, 0.0

        lm = res.multi_hand_landmarks[0].landmark
        h, w = frame_bgr.shape[:2]
        points2d = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float64)
        scores = np.array([p.visibility if hasattr(p, "visibility") else 1.0
                           for p in lm], dtype=np.float64)

        # world landmarks: 同一次推理给出的手部局部 3D（米），乘 1000 转 mm。
        # 这是 PnP 最合适的 3D 目标点：与 2D 检测来自同一模型，个体手型自洽。
        if res.multi_hand_world_landmarks:
            wl = res.multi_hand_world_landmarks[0].landmark
            self.last_world = np.array([[p.x, p.y, p.z] for p in wl], dtype=np.float64) * 1000.0
        else:
            self.last_world = None
        return points2d, float(np.mean(scores))

    def close(self):
        self._hands.close()
