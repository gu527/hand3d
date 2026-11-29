"""相机标定模块 — 张正友标定法封装。

技术要点（面试常问）:
  1. 内参矩阵 K = [[fx, s, cx], [0, fy, cy], [0, 0, 1]]
     - fx/fy 是以像素为单位的焦距（物理焦距 f_mm / 像元尺寸）
     - cx/cy 是光轴与像面的交点，通常接近图像中心但并不相等
  2. 畸变模型: 径向 (k1, k2, k3) + 切向 (p1, p2)
     - 广角/便宜摄像头畸变大，标定后必须去畸变再做 PnP
  3. 张正友法: 用平面棋盘格在不同视角下的单应性 H 约束内参
     - 每个视角提供 2 个约束，内参 5 个自由度 → 至少 3 个视角，工程上取 15-30 个
     - 视角要覆盖画面四周，否则边缘畸变欠约束
  4. 验收指标: 重投影误差 RMS < 0.5 px（sub-pixel 角点提取是关键）
"""

import json
from pathlib import Path

import cv2
import numpy as np


def imread_unicode(path):
    """cv2.imread 读不了中文路径（返回 None，不报错），统一走 fromfile + imdecode。"""
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
        if buf.size == 0:
            return None
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


def imwrite_unicode(path, img):
    """cv2.imwrite 写不了中文路径（静默返回 False），统一走 imencode + 二进制写。"""
    ok, buf = cv2.imencode(Path(path).suffix or ".png", img)
    if not ok:
        return False
    with open(str(path), "wb") as f:
        f.write(buf.tobytes())
    return True


class Calibrator:
    """棋盘格相机标定。

    Args:
        pattern_size: 棋盘格内角点数 (cols, rows)，如 9x6
        square_mm: 单个方格边长（mm），保证尺度可溯源
    """

    def __init__(self, pattern_size=(9, 6), square_mm=25.0):
        self.pattern_size = pattern_size
        self.square_mm = square_mm
        self.K = None          # 内参矩阵 3x3
        self.dist = None       # 畸变系数 (k1, k2, p1, p2, k3)
        self.rms = None        # 重投影误差
        self.image_size = None

    # ------------------------------------------------------------------
    # 真实标定: 从棋盘格图片文件夹
    # ------------------------------------------------------------------
    def calibrate_from_images(self, image_dir, debug_save_dir=None):
        """从一组棋盘格照片完成标定。

        Returns:
            (K, dist, rms)
        """
        image_dir = Path(image_dir)
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        files = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in exts)
        if len(files) < 10:
            raise ValueError(f"图片太少({len(files)}张)，至少需要 10 张不同视角")

        objp = self._object_points()
        obj_points, img_points, used = [], [], []

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        for f in files:
            img = imread_unicode(f)
            if img is None:
                print(f"[calib] 跳过 {f.name}: 读不到（路径或文件损坏）")
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # 所有图必须同尺寸，否则 calibrateCamera 的内参没有统一尺度
            if self.image_size is None:
                self.image_size = gray.shape[::-1]
            elif gray.shape[::-1] != self.image_size:
                print(f"[calib] 跳过 {f.name}: 尺寸 {gray.shape[::-1]} 与首张 {self.image_size} 不一致")
                continue

            found, corners = cv2.findChessboardCorners(
                gray, self.pattern_size,
                cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE,
            )
            if not found:
                print(f"[calib] 跳过 {f.name}: 没检出 {self.pattern_size} 内角点")
                continue
            # 亚像素角点细化 — 决定重投影误差能否进入 sub-pixel
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            obj_points.append(objp)
            img_points.append(corners)
            used.append(f)

        if len(obj_points) < 8:
            raise ValueError(f"成功检测角点的图片太少({len(obj_points)}张)")

        rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
            obj_points, img_points, self.image_size, None, None
        )
        self.K, self.dist, self.rms = K, dist, rms

        if debug_save_dir:
            self._save_debug(debug_save_dir, used, obj_points, img_points, rvecs, tvecs)

        print(f"[calib] 使用 {len(obj_points)}/{len(files)} 张图片")
        print(f"[calib] 重投影误差 RMS = {rms:.3f} px {'OK' if rms < 0.5 else '!! >0.5px 建议重拍'}")
        return K, dist, rms

    def _object_points(self):
        """棋盘格世界坐标（Z=0 平面，单位 mm）。"""
        cols, rows = self.pattern_size
        objp = np.zeros((cols * rows, 3), np.float32)
        objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * self.square_mm
        return objp

    # ------------------------------------------------------------------
    # 合成数据自检: 已知真值 → 标定 → 对比
    # ------------------------------------------------------------------
    def synthetic_self_test(self, image_size=(1920, 1080), n_views=20, noise_px=0.15, seed=0):
        """无摄像头验证标定代码正确性。

        构造已知 K_true/dist_true 的虚拟相机，把棋盘格投影到 20 个随机位姿，
        加 0.15px 高斯噪声模拟角点提取误差，再跑 calibrateCamera 反解，
        对比内参恢复精度。
        """
        rng = np.random.default_rng(seed)
        cols, rows = self.pattern_size
        objp = self._object_points()

        K_true = np.array(
            [[1400.0, 0.0, image_size[0] / 2],
             [0.0, 1400.0, image_size[1] / 2],
             [0.0, 0.0, 1.0]]
        )
        dist_true = np.array([-0.05, 0.01, 0.001, 0.0005, -0.0001])

        obj_points, img_points = [], []
        for _ in range(n_views):
            rvec = rng.normal(0, 0.35, 3)
            rvec[2] *= 2.0  # 偏航可以更大
            tvec = np.array([rng.uniform(-60, 60), rng.uniform(-40, 40), rng.uniform(320, 520)])
            pts2d, _ = cv2.projectPoints(objp, rvec, tvec, K_true, dist_true)
            pts2d = pts2d + rng.normal(0, noise_px, pts2d.shape)  # 角点提取噪声
            obj_points.append(objp.astype(np.float32))
            img_points.append(pts2d.astype(np.float32))

        rms, K_est, dist_est, _, _ = cv2.calibrateCamera(
            obj_points, img_points, image_size, None, None
        )

        fx_err = abs(K_est[0, 0] - K_true[0, 0])
        fy_err = abs(K_est[1, 1] - K_true[1, 1])
        cx_err = abs(K_est[0, 2] - K_true[0, 2])
        cy_err = abs(K_est[1, 2] - K_true[1, 2])
        return {
            "rms": rms,
            "fx_err_px": fx_err, "fy_err_px": fy_err,
            "cx_err_px": cx_err, "cy_err_px": cy_err,
            "K_true": K_true, "K_est": K_est,
            "dist_true": dist_true, "dist_est": dist_est.ravel(),
        }

    # ------------------------------------------------------------------
    def K_for(self, w, h):
        """把标定内参缩放到实际分辨率。

        同一台相机换分辨率运行时，fx/fy/cx/cy 必须按比例缩放，否则深度会差整数倍
        （标定在 1920x1080、demo 跑 640x480，不缩放会让 t.z 变成真值的 1/3）。
        畸变系数是归一化的，与分辨率无关，不用缩放。
        """
        K = np.array(self.K, dtype=np.float64, copy=True)
        if self.image_size:
            cw, ch = self.image_size
            if (cw, ch) != (w, h):
                sx, sy = w / float(cw), h / float(ch)
                K[0, 0] *= sx
                K[0, 2] *= sx
                K[1, 1] *= sy
                K[1, 2] *= sy
        return K

    def _save_debug(self, out_dir, used, obj_points, img_points, rvecs, tvecs):
        """把检出角点的图另存一份，方便判断哪张视角不理想。"""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for f, ip in zip(used, img_points):
            img = imread_unicode(f)
            if img is None:
                continue
            cv2.drawChessboardCorners(img, self.pattern_size, ip, True)
            imwrite_unicode(out_dir / f.name, img)
        print(f"[calib] 检出角点的图已存到 {out_dir}")

    def save(self, path):
        Path(path).write_text(json.dumps(
            {"K": self.K.tolist(), "dist": self.dist.ravel().tolist(),
             "rms": self.rms, "image_size": self.image_size,
             "pattern_size": self.pattern_size, "square_mm": self.square_mm},
            indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        c = cls(tuple(d["pattern_size"]), d["square_mm"])
        c.K = np.array(d["K"])
        c.dist = np.array(d["dist"])
        c.rms = d["rms"]
        c.image_size = tuple(d["image_size"])
        return c
