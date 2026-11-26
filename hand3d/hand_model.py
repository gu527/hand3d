"""手部 21 关键点 3D 模板（单位: mm，右手，张开姿态，掌心朝 +z）。

坐标系: 原点=手腕(landmark 0)，x 轴指向拇指方向，y 轴指向手指方向，z 轴出掌心。
数据为成人手的工程近似值；如需更高精度可替换为 MANO 参数化模型输出。

技术要点（面试常问）:
  - PnP 的精度取决于 3D 模板与真实手的匹配程度（形状/尺度误差直接进入位姿误差）
  - 21 个点近似共面（z 变化 ~20mm），对 IPPE/SQPNP 友好，对迭代法有退化风险
  - 尺度由模板的绝对尺寸决定: 解出的平移 t 的 z 分量即手到相机的真实距离
"""

import numpy as np

# MediaPipe Hands 21 关键点名称（按官方索引）
LANDMARK_NAMES = [
    "WRIST",
    "THUMB_CMC", "THUMB_MCP", "THUMB_IP", "THUMB_TIP",
    "INDEX_MCP", "INDEX_PIP", "INDEX_DIP", "INDEX_TIP",
    "MIDDLE_MCP", "MIDDLE_PIP", "MIDDLE_DIP", "MIDDLE_TIP",
    "RING_MCP", "RING_PIP", "RING_DIP", "RING_TIP",
    "PINKY_MCP", "PINKY_PIP", "PINKY_DIP", "PINKY_TIP",
]

# 21 点 3D 坐标 (x, y, z)，单位 mm
HAND_LANDMARKS_3D = np.array(
    [
        [0.0, 0.0, 0.0],      # 0  WRIST
        [40.0, -25.0, 10.0],  # 1  THUMB_CMC
        [60.0, -45.0, 15.0],  # 2  THUMB_MCP
        [78.0, -62.0, 18.0],  # 3  THUMB_IP
        [92.0, -78.0, 20.0],  # 4  THUMB_TIP
        [55.0, 45.0, 0.0],    # 5  INDEX_MCP
        [58.0, 72.0, 5.0],    # 6  INDEX_PIP
        [60.0, 90.0, 8.0],    # 7  INDEX_DIP
        [61.0, 105.0, 10.0],  # 8  INDEX_TIP
        [20.0, 48.0, 0.0],    # 9  MIDDLE_MCP
        [21.0, 78.0, 5.0],    # 10 MIDDLE_PIP
        [22.0, 98.0, 8.0],    # 11 MIDDLE_DIP
        [23.0, 115.0, 10.0],  # 12 MIDDLE_TIP
        [-12.0, 44.0, 0.0],   # 13 RING_MCP
        [-14.0, 71.0, 5.0],   # 14 RING_PIP
        [-15.0, 89.0, 8.0],   # 15 RING_DIP
        [-16.0, 104.0, 10.0], # 16 RING_TIP
        [-42.0, 35.0, 0.0],   # 17 PINKY_MCP
        [-45.0, 58.0, 5.0],   # 18 PINKY_PIP
        [-46.0, 73.0, 8.0],   # 19 PINKY_DIP
        [-47.0, 86.0, 10.0],  # 20 PINKY_TIP
    ],
    dtype=np.float64,
)

# MediaPipe Hands 骨架连接关系（用于可视化）
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # 拇指
    (0, 5), (5, 6), (6, 7), (7, 8),          # 食指
    (5, 9), (9, 10), (10, 11), (11, 12),     # 中指
    (9, 13), (13, 14), (14, 15), (15, 16),   # 无名指
    (13, 17), (17, 18), (18, 19), (19, 20),  # 小指
    (0, 17),                                 # 掌根
]
