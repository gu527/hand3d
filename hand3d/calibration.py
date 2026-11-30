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


def imwrite_unicode(path, img, quality=95):
    """cv2.imwrite 写不了中文路径（静默返回 False），统一走 imencode + 二进制写。

    quality 只对 jpg/jpeg 生效：角点精度被 JPEG 压缩直接影响，采集帧存 98。
    """
    ext = Path(path).suffix or ".png"
    params = []
    if ext.lower() in (".jpg", ".jpeg"):
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    ok, buf = cv2.imencode(ext, img, params)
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

        # 视角不足（20 个左右）时 k3 会乱跳（本机实测 k3=0.206），固定 k3 用 4 系数更稳
        flags = cv2.CALIB_FIX_K3
        rms0, K0, dist0, rvecs0, tvecs0 = cv2.calibrateCamera(
            obj_points, img_points, self.image_size, None, None, flags=flags
        )

        # 两轮: 先算每帧残差，剔除明显离群的帧再标一次。
        # 打印纸板不平时个别帧残差会翻倍，剔除后 RMS 能降 20-30%，但保留帧不能太少，
        # 否则等于把解的自由度也一起删掉了。
        per = []
        for i in range(len(obj_points)):
            proj, _ = cv2.projectPoints(obj_points[i], rvecs0[i], tvecs0[i], K0, dist0)
            e = np.linalg.norm(proj.reshape(-1, 2) - img_points[i].reshape(-1, 2), axis=1)
            per.append(float(np.sqrt((e ** 2).mean())))

        thr = max(float(np.median(per)) * 2.0, 1.2)
        keep = [i for i, v in enumerate(per) if v <= thr]
        if len(keep) >= 8 and len(keep) >= int(0.6 * len(per)) and len(keep) < len(per):
            n_drop = len(per) - len(keep)
            obj_points = [obj_points[i] for i in keep]
            img_points = [img_points[i] for i in keep]
            used = [used[i] for i in keep]
            rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
                obj_points, img_points, self.image_size, None, None, flags=flags
            )
            print(f"[calib] 剔除 {n_drop} 帧离群（残差 >{thr:.2f}px），用 {len(keep)}/{len(keep)+n_drop} 帧重标定")
            self.K, self.dist, self.rms = K, dist, rms
        else:
            print(f"[calib] 残差分布均匀（中位 {np.median(per):.3f}px），不剔除")
            self.K, self.dist, self.rms = K0, dist0, rms0
            rvecs, tvecs = rvecs0, tvecs0

        if debug_save_dir:
            self._save_debug(debug_save_dir, used, obj_points, img_points, rvecs, tvecs)

        print(f"[calib] 使用 {len(obj_points)}/{len(files)} 张图片")
        print(f"[calib] 重投影误差 RMS = {self.rms:.3f} px "
              f"{'OK' if self.rms < 0.5 else '!! >0.5px 建议重拍'}")
        return self.K, self.dist, self.rms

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
                # 宽高比不同说明不是"同一相机换分辨率"，而是图被裁剪/拉伸过。
                # 这时不能分别按 x/y 缩放（会把 fx/fy 的比例弄坏），只能按宽度等比缩放并警告。
                if abs(sx - sy) / max(sx, sy) > 0.02:
                    print(f"[calib] ⚠ 宽高比不一致 {cw}x{ch} -> {w}x{h}，按宽度等比缩放内参；"
                          f"如果这张图被裁过，深度尺度会偏，不要作为精度结论引用")
                    sy = sx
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
