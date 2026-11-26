"""solvePnP 3D 姿态解算模块。

技术要点（面试常问）:
  1. PnP 问题定义: 已知 n 个 3D 点（手部模板）、它们的 2D 投影（关键点检测）、
     相机内参 K，求手坐标系到相机坐标系的刚体变换 (R | t)。
  2. 最少点数: 3 点非共线 (P3P) 或 4 点非共面；21 点超定方程 → 最小二乘。
  3. 平面退化: 手部 21 点近似共面（z 范围仅 ~20mm），经典迭代法
     (ITERATIVE) 在纯平面下存在二义性 → 选用 SQPNP（对平面/非平面统一稳定）。
     IPPE 也是平面专用的好选择。
  4. 抗外点: 关键点误检是常态，生产环境应使用 SOLVEPNP_ITERATIVE +
     RANSAC（solvePnPRansac），内点一致性可过滤误检帧。
  5. 输出: R,t 将模板点变换到相机坐标系；第 i 个关键点的相机系 3D 坐标 =
     R @ template[i] + t。t 的 z 分量 = 手腕到相机的真实距离（mm）。
"""

import cv2
import numpy as np

from .hand_model import HAND_LANDMARKS_3D


class HandPoseSolver:
    """基于 21 个 2D 关键点 + 3D 手模板 + 相机内参的位姿解算器。"""

    def __init__(self, K, dist=None):
        self.K = np.asarray(K, dtype=np.float64)
        self.dist = np.asarray(dist, dtype=np.float64) if dist is not None else None

    def solve(self, points2d, use_ransac=False, world3d=None):
        """解算手部位姿。

        Args:
            points2d: (21, 2) 像素坐标（已去畸变后的图像坐标）
            use_ransac: 生产环境建议 True（抗关键点误检）
            world3d: 可选，(21, 3) 手部局部 3D 点（mm）。传 MediaPipe 的
                world landmarks 时，3D 目标点与 2D 检测来自同一次推理，
                个体手型自洽；不传则退回固定模板 HAND_LANDMARKS_3D。

                为什么需要它: 固定模板是「平均手」，腕到中指指尖只有 117.7mm
                （成人实际 180-200mm），且拇指方位与真实手差很多。拿它配真实手，
                重投影残差可达 100+ px，RANSAC 一个内点都找不到 —— 位姿直接解不出。

        Returns:
            (R, t, points3d_cam): 旋转矩阵 3x3、平移 (3,)、
            21 个关键点在相机坐标系下的 3D 坐标 (21, 3)，单位 mm
        """
        pts2d = np.asarray(points2d, dtype=np.float64).reshape(-1, 2)
        if pts2d.shape[0] != 21:
            raise ValueError(f"需要 21 个关键点，收到 {pts2d.shape[0]}")

        obj = HAND_LANDMARKS_3D if world3d is None else np.asarray(world3d, dtype=np.float64).reshape(-1, 3)
        if obj.shape[0] != 21:
            raise ValueError(f"3D 点需要 21 个，收到 {obj.shape[0]}")

        flags = cv2.SOLVEPNP_SQPNP  # 近共面点集首选
        if use_ransac:
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                obj, pts2d, self.K, self.dist,
                flags=flags, reprojectionError=4.0, confidence=0.99,
            )
        else:
            ok, rvec, tvec = cv2.solvePnP(
                obj, pts2d, self.K, self.dist, flags=flags
            )
        if not ok:
            return None, None, None

        # SQPNP 是闭式解，最小化代数误差；再用 LM 在重投影误差上收敛几步
        try:
            rvec, tvec = cv2.solvePnPRefineLM(obj, pts2d, self.K, self.dist, rvec, tvec)
        except cv2.error:
            pass

        R, _ = cv2.Rodrigues(rvec)
        t = tvec.ravel()
        pts3d_cam = (R @ obj.T).T + t
        return R, t, pts3d_cam

    def reprojection_error(self, R, t, points2d, obj3d=None):
        """解算质量自检: 反投影误差（px）。>3px 说明模板或关键点有问题。"""
        pts2d = np.asarray(points2d, dtype=np.float64).reshape(-1, 2)
        obj = HAND_LANDMARKS_3D if obj3d is None else np.asarray(obj3d, dtype=np.float64).reshape(-1, 3)
        rvec, _ = cv2.Rodrigues(R)
        proj, _ = cv2.projectPoints(obj, rvec, t, self.K, self.dist)
        return float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - pts2d, axis=1)))

    # ------------------------------------------------------------------
    # 合成数据自检
    # ------------------------------------------------------------------
    def synthetic_self_test(self, n_trials=100, noise_px=1.0, seed=0):
        """无摄像头验证 PnP 链路: 已知真值位姿 → 投影加噪 → 解算 → 对比。"""
        rng = np.random.default_rng(seed)
        K = self.K
        pos_errs, rot_errs = [], []

        for _ in range(n_trials):
            rvec_true = rng.normal(0, 0.5, 3)
            t_true = np.array([rng.uniform(-80, 80), rng.uniform(-60, 60), rng.uniform(300, 600)])
            pts2d, _ = cv2.projectPoints(HAND_LANDMARKS_3D, rvec_true, t_true, K, None)
            pts2d = pts2d + rng.normal(0, noise_px, pts2d.shape)  # 检测噪声

            R, t, _ = self.solve(pts2d.reshape(-1, 2))
            if R is None:
                continue

            pos_errs.append(np.linalg.norm(t - t_true))
            R_true, _ = cv2.Rodrigues(rvec_true)
            dR = np.clip((np.trace(R_true @ R.T) - 1) / 2, -1, 1)
            rot_errs.append(np.degrees(np.arccos(dR)))

        return {
            "n_trials": n_trials,
            "noise_px": noise_px,
            "pos_err_mean_mm": float(np.mean(pos_errs)),
            "pos_err_p95_mm": float(np.percentile(pos_errs, 95)),
            "rot_err_mean_deg": float(np.mean(rot_errs)),
            "rot_err_p95_deg": float(np.percentile(rot_errs, 95)),
        }
