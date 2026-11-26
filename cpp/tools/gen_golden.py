# -*- coding: utf-8 -*-
"""
生成 golden 数据并用 Python/OpenCV 验证 PnP 链路：
  model(21x3 mm) -> 真值 R,t -> projectPoints -> 加像素噪声 -> solvePnPRansac -> refine
产物:
  data/img_points.csv   21 行 "x,y"（模拟检测到的 2D 关键点，px）
  data/golden.json      内参、真值、Python 求解结果、误差
用途: C++ 版读同一份 img_points.csv，输出应与 golden.json 一致（容差 1e-3）。
"""
import json
import os
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")

W, H = 640, 480
FX = FY = 520.0
CX, CY = W / 2.0, H / 2.0
K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1]], dtype=np.float64)

TRUE_RVEC = np.array([0.25, -0.35, 0.12], dtype=np.float64)   # rad
TRUE_TVEC = np.array([25.0, -40.0, 380.0], dtype=np.float64)  # mm
NOISE_PX = 0.5


def main():
    model = np.loadtxt(os.path.join(DATA, "hand_model.csv"), delimiter=",",
                       dtype=np.float64)[:, 1:4]
    assert model.shape == (21, 3)
    objp = model.reshape(-1, 1, 3).astype(np.float64)

    img, _ = cv2.projectPoints(objp, TRUE_RVEC, TRUE_TVEC, K, None)
    img = img.reshape(-1, 2)
    rng = np.random.default_rng(7)
    noisy = img + rng.normal(0.0, NOISE_PX, img.shape)

    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        objp, noisy, K, None, flags=cv2.SOLVEPNP_EPNP,
        iterationsCount=100, reprojectionError=3.0, confidence=0.99)
    assert ok, "solvePnPRansac failed"
    rvec, tvec = cv2.solvePnPRefineLM(objp, noisy, K, None, rvec, tvec)

    proj, _ = cv2.projectPoints(objp, rvec, tvec, K, None)
    resid = np.linalg.norm(proj.reshape(-1, 2) - noisy, axis=1)
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    t_err = float(np.linalg.norm(tvec.ravel() - TRUE_TVEC))
    # 旋转误差 (deg)
    R_est, _ = cv2.Rodrigues(rvec)
    R_true, _ = cv2.Rodrigues(TRUE_RVEC)
    ang = np.degrees(np.arccos(np.clip((np.trace(R_est @ R_true.T) - 1) / 2, -1, 1)))

    np.savetxt(os.path.join(DATA, "img_points.csv"), noisy, fmt="%.6f", delimiter=",")

    golden = {
        "camera": {"width": W, "height": H, "fx": FX, "fy": FY, "cx": CX, "cy": CY,
                   "noise_px": NOISE_PX},
        "true": {"rvec": TRUE_RVEC.tolist(), "tvec": TRUE_TVEC.tolist()},
        "python": {
            "rvec": rvec.ravel().tolist(), "tvec": tvec.ravel().tolist(),
            "inliers": int(inliers.size), "reproj_rmse_px": rmse,
            "t_error_mm": t_err, "rot_error_deg": float(ang),
        },
    }
    with open(os.path.join(DATA, "golden.json"), "w", encoding="utf-8") as f:
        json.dump(golden, f, ensure_ascii=False, indent=2)

    print("=== 链路自检 (Python/OpenCV) ===")
    print(f"内参 fx={FX:.0f} cx={CX:.0f} cy={CY:.0f} | 噪声 sigma={NOISE_PX}px")
    print(f"真值 tvec(mm) = {TRUE_TVEC}")
    print(f"求解 tvec(mm) = {np.round(tvec.ravel(), 3)}")
    print(f"位置误差 = {t_err:.3f} mm | 旋转误差 = {ang:.3f} deg")
    print(f"重投影 RMSE = {rmse:.3f} px | 内点 = {inliers.size}/21")
    print("wrote", os.path.join(DATA, "img_points.csv"), "& golden.json")


if __name__ == "__main__":
    main()

