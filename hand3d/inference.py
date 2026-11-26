"""推理后端抽象 — MediaPipe 与 ONNX Runtime 双实现。

部署技术要点（面试常问）:
  1. 为什么要换推理后端: MediaPipe Python solutions 是"黑盒全家桶"
     (模型+前后处理捆绑)，转 ONNX 后可自由做 INT8 量化 / TensorRT
     engine / 算子融合，并摆脱 mediapipe 对 Python 版本的锁定 (<=3.12)。
  2. MediaPipe hand landmark 模型结构: 输入 1x3x224x224 BGR 归一化图,
     输出 21×3 归一化关键点 (63 维) + 手存在置信度 + 左右手。
     上游需 palm detector 提供旋转对齐的手部 ROI（两阶段）。
  3. ONNX 后端保留与 MediaPipe 后端完全一致的 detect(frame) 接口，
     pipeline 其余层零改动 —— 依赖倒置，换后端不动业务代码。
  4. 量化注意: 关键点回归对精度敏感，INT8 需校准集（采集 200 张
     自家场景图）；先 PTQ FP16 无损提速，INT8 前必须对比 MPJPE。
"""

from abc import ABC, abstractmethod

import numpy as np


class KeypointBackend(ABC):
    """统一接口: BGR 帧 → (21,2) 像素坐标 + 置信度。"""

    @abstractmethod
    def detect(self, frame_bgr):
        ...

    def close(self):
        pass


class MediaPipeBackend(KeypointBackend):
    """MediaPipe Hands（基准后端，需 Python 3.10-3.12）。"""

    def __init__(self, max_hands=1, min_det_conf=0.6, min_track_conf=0.5):
        from .keypoint import HandKeypointDetector  # 延迟导入, 复用封装
        self._det = HandKeypointDetector(max_hands, min_det_conf, min_track_conf)

    def detect(self, frame_bgr):
        return self._det.detect(frame_bgr)

    def close(self):
        self._det.close()


class ONNXLandmarkBackend(KeypointBackend):
    """ONNX Runtime 后端: palm ROI → hand landmark 回归。

    需先准备两个 onnx 模型（转换步骤见 README「部署」章节）:
      - models/palm_detector.onnx     (blaze_palm_short_range)
      - models/hand_landmark.onnx     (hand_landmark_full)
    无模型文件时抛 FileNotFoundError 并给出转换指引。
    """

    INPUT_SIZE = 224  # hand landmark 模型输入边长

    def __init__(self, model_dir="models", providers=None):
        import onnxruntime as ort
        from pathlib import Path
        mdir = Path(model_dir)
        lm_path = mdir / "hand_landmark.onnx"
        if not lm_path.exists():
            raise FileNotFoundError(
                f"未找到 {lm_path}。转换步骤: 见 README「部署」章节"
                "(MediaPipe .tflite → tf2onnx → onnx)。"
            )
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._sess = ort.InferenceSession(
            str(lm_path), so, providers=providers or ["CPUExecutionProvider"]
        )
        self._input_name = self._sess.get_inputs()[0].name
        self._palm = None  # palm detector 后续接入; 演示阶段由 ROI 提供方传入

    def preprocess(self, roi_bgr):
        """手部 ROI → 1x3x224x224 float32 [0,1] 归一化 (NCHW)。"""
        import cv2
        x = cv2.resize(roi_bgr, (self.INPUT_SIZE, self.INPUT_SIZE))
        x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return x.transpose(2, 0, 1)[None]

    def infer_roi(self, roi_bgr, roi_box):
        """对给定手部 ROI 推理 21 关键点，映射回原图像素坐标。

        roi_box: (cx, cy, w, h, angle) 旋转 ROI 参数（来自 palm detector）。
        """
        inp = self.preprocess(roi_bgr)
        outs = self._sess.run(None, {self._input_name: inp})
        lm_norm = outs[0].reshape(-1, 3)  # (21, 3) 归一化坐标
        cx, cy, w, h = roi_box[:4]
        pts = np.empty((21, 2), dtype=np.float64)
        pts[:, 0] = cx + lm_norm[:, 0] * w        # 简化: 忽略旋转角的小角度情形
        pts[:, 1] = cy + lm_norm[:, 1] * h
        conf = float(np.clip(outs[1].ravel()[0], 0.0, 1.0)) if len(outs) > 1 else 1.0
        return pts, conf

    def detect(self, frame_bgr):
        if self._palm is None:
            raise NotImplementedError(
                "ONNX 后端需接入 palm detector 提供 ROI; "
                "当前阶段请使用 MediaPipeBackend 跑通端到端, "
                "再切换本后端做性能对比。"
            )
        return self._palm(frame_bgr)


def load_backend(name="mediapipe", **kwargs):
    """工厂函数: name='mediapipe' | 'onnx'。"""
    if name == "mediapipe":
        return MediaPipeBackend(**kwargs)
    if name == "onnx":
        return ONNXLandmarkBackend(**kwargs)
    raise ValueError(f"未知后端: {name}")
