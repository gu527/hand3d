// hand3d_pnp_pure.cpp —— hand3d 的零依赖 C++ 位姿解算后端
//
// 与 hand3d_pnp.cpp（OpenCV 版）共用同一份输入、同一份 JSON 输出，可直接对账。
// 之所以有这一版：装不上 OpenCV 的机器（本机只有 MinGW 4.9.2、无 MSVC/vcpkg）也能
// 编译并验证解算链路，避免"代码写了但从没编译过"。
//
// 管线（全部自己实现，只依赖 C++11 标准库）：
//   [1] DLT 线性解：解 12x12 正规方程的最小奇异向量 -> 投影矩阵 P
//   [2] 极分解：把 K*P[:, :3] 拉成最近旋转矩阵（迭代 R <- (R + R^-T)/2）
//   [3] 高斯牛顿（LM 阻尼）：数值雅可比 + 重投影残差最小化
//   [4] 残差剔点：超过 max(3px, 2*median) 的点视为误检，用内点重解一轮
//
// 构建（无需 OpenCV / CMake）：
//   g++ -O2 -std=c++11 hand3d_pnp_pure.cpp -o build/hand3d_pnp_pure.exe
// 用法：
//   hand3d_pnp_pure.exe --points data/img_points.csv
//   hand3d_pnp_pure.exe --points data/img_points.csv --model data/hand_model.csv
//   hand3d_pnp_pure.exe --points data/img_points.csv --bench 500

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

// ===== 相机内参（与 data/golden.json 一致，可用 --fx/--fy/--cx/--cy 覆盖） =====
static double g_fx = 520.0, g_fy = 520.0, g_cx = 320.0, g_cy = 240.0;
static bool g_debug = false;  // 由 main 读一次环境变量，避免在热循环里反复 getenv

// ===== 21 点手部模板 (mm)，与 hand3d/hand_model.py 的 HAND_LANDMARKS_3D 一致 =====
static const double HAND_MODEL[21][3] = {
    {0.0, 0.0, 0.0},        {40.0, -25.0, 10.0},   {60.0, -45.0, 15.0},
    {78.0, -62.0, 18.0},    {92.0, -78.0, 20.0},   {55.0, 45.0, 0.0},
    {58.0, 72.0, 5.0},      {60.0, 90.0, 8.0},     {61.0, 105.0, 10.0},
    {20.0, 48.0, 0.0},      {21.0, 78.0, 5.0},     {22.0, 98.0, 8.0},
    {23.0, 115.0, 10.0},    {-12.0, 44.0, 0.0},    {-14.0, 71.0, 5.0},
    {-15.0, 89.0, 8.0},     {-16.0, 104.0, 10.0},  {-42.0, 35.0, 0.0},
    {-45.0, 58.0, 5.0},     {-46.0, 73.0, 8.0},    {-47.0, 86.0, 10.0}};

struct Vec2 { double x, y; Vec2() : x(0), y(0) {} Vec2(double a, double b) : x(a), y(b) {} };
struct Vec3 { double v[3]; Vec3() { v[0] = v[1] = v[2] = 0; } Vec3(double a, double b, double c) { v[0] = a; v[1] = b; v[2] = c; } };

typedef double M3[3][3];

// ================= 3x3 线性代数 =================
static double det3(const M3 a) {
    return a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
         - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
         + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
}

static bool inv3(const M3 a, M3 out) {
    double d = det3(a);
    if (std::fabs(d) < 1e-12) return false;
    double id = 1.0 / d;
    out[0][0] = (a[1][1] * a[2][2] - a[1][2] * a[2][1]) * id;
    out[0][1] = (a[0][2] * a[2][1] - a[0][1] * a[2][2]) * id;
    out[0][2] = (a[0][1] * a[1][2] - a[0][2] * a[1][1]) * id;
    out[1][0] = (a[1][2] * a[2][0] - a[1][0] * a[2][2]) * id;
    out[1][1] = (a[0][0] * a[2][2] - a[0][2] * a[2][0]) * id;
    out[1][2] = (a[0][2] * a[1][0] - a[0][0] * a[1][2]) * id;
    out[2][0] = (a[1][0] * a[2][1] - a[1][1] * a[2][0]) * id;
    out[2][1] = (a[0][1] * a[2][0] - a[0][0] * a[2][1]) * id;
    out[2][2] = (a[0][0] * a[1][1] - a[0][1] * a[1][0]) * id;
    return true;
}

static void mul3(const M3 a, const M3 b, M3 out) {
    M3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            r[i][j] = 0.0;
            for (int k = 0; k < 3; ++k) r[i][j] += a[i][k] * b[k][j];
        }
    std::memcpy(out, r, sizeof(M3));
}

static void mat_vec3(const M3 a, const Vec3& x, Vec3& y) {
    for (int i = 0; i < 3; ++i) y.v[i] = a[i][0] * x.v[0] + a[i][1] * x.v[1] + a[i][2] * x.v[2];
}

// ================= Rodrigues =================
static void rvec_to_R(const Vec3& r, M3 R) {
    double th = std::sqrt(r.v[0] * r.v[0] + r.v[1] * r.v[1] + r.v[2] * r.v[2]);
    if (th < 1e-12) {
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) R[i][j] = (i == j) ? 1.0 : 0.0;
        return;
    }
    double kx = r.v[0] / th, ky = r.v[1] / th, kz = r.v[2] / th;
    double c = std::cos(th), s = std::sin(th), t = 1.0 - c;
    R[0][0] = c + kx * kx * t;      R[0][1] = kx * ky * t - kz * s; R[0][2] = kx * kz * t + ky * s;
    R[1][0] = ky * kx * t + kz * s; R[1][1] = c + ky * ky * t;      R[1][2] = ky * kz * t - kx * s;
    R[2][0] = kz * kx * t - ky * s; R[2][1] = kz * ky * t + kx * s; R[2][2] = c + kz * kz * t;
}

static Vec3 R_to_rvec(const M3 R) {
    double tr = R[0][0] + R[1][1] + R[2][2];
    double cth = (tr - 1.0) * 0.5;
    if (cth > 1.0) cth = 1.0;
    if (cth < -1.0) cth = -1.0;
    double th = std::acos(cth);
    if (th < 1e-9) return Vec3(0, 0, 0);
    double s = 2.0 * std::sin(th);
    Vec3 r((R[2][1] - R[1][2]) / s, (R[0][2] - R[2][0]) / s, (R[1][0] - R[0][1]) / s);
    double n = std::sqrt(r.v[0] * r.v[0] + r.v[1] * r.v[1] + r.v[2] * r.v[2]);
    if (n < 1e-12) return Vec3(0, 0, 0);
    // 归一化到 theta
    for (int i = 0; i < 3; ++i) r.v[i] *= th / n;
    return r;
}

// ================= 对称矩阵 Jacobi 特征分解 =================
// A 为 n x n 对称阵；d 输出特征值（升序无关），V 的第 j 列是第 j 个特征向量
static void eigen_sym(int n, double A[12][12], double V[12][12], double d[12]) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) V[i][j] = (i == j) ? 1.0 : 0.0;

    for (int sweep = 0; sweep < 40; ++sweep) {
        double off = 0.0;
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j) off += A[i][j] * A[i][j];
        if (off < 1e-24) break;

        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q) {
                double apq = A[p][q];
                if (std::fabs(apq) < 1e-18) continue;
                double theta = (A[q][q] - A[p][p]) / (2.0 * apq);
                double t = (theta >= 0.0 ? 1.0 : -1.0) /
                           (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                double c = 1.0 / std::sqrt(t * t + 1.0);
                double s = t * c;

                for (int k = 0; k < n; ++k) {
                    if (k == p || k == q) continue;
                    double akp = A[k][p], akq = A[k][q];
                    A[k][p] = c * akp - s * akq;
                    A[p][k] = A[k][p];
                    A[k][q] = s * akp + c * akq;
                    A[q][k] = A[k][q];
                }
                double app = A[p][p], aqq = A[q][q];
                A[p][p] = app - t * apq;
                A[q][q] = aqq + t * apq;
                A[p][q] = A[q][p] = 0.0;

                for (int k = 0; k < n; ++k) {
                    double vkp = V[k][p], vkq = V[k][q];
                    V[k][p] = c * vkp - s * vkq;
                    V[k][q] = s * vkp + c * vkq;
                }
            }
    }
    for (int i = 0; i < n; ++i) d[i] = A[i][i];
}

// ================= 投影 =================
static void project(const std::vector<Vec3>& obj, const M3 R, const Vec3& t,
                    std::vector<Vec2>& out) {
    out.resize(obj.size());
    for (size_t i = 0; i < obj.size(); ++i) {
        Vec3 p;
        mat_vec3(R, obj[i], p);
        p.v[0] += t.v[0];
        p.v[1] += t.v[1];
        p.v[2] += t.v[2];
        double z = p.v[2];
        if (std::fabs(z) < 1e-9) z = 1e-9;
        out[i].x = g_fx * p.v[0] / z + g_cx;
        out[i].y = g_fy * p.v[1] / z + g_cy;
    }
}

static double rmse_of(const std::vector<Vec3>& obj, const M3 R, const Vec3& t,
                      const std::vector<Vec2>& img, std::vector<double>* per_point = 0) {
    std::vector<Vec2> proj;
    project(obj, R, t, proj);
    double acc = 0.0;
    if (per_point) per_point->assign(obj.size(), 0.0);
    for (size_t i = 0; i < obj.size(); ++i) {
        double dx = proj[i].x - img[i].x, dy = proj[i].y - img[i].y;
        double e = std::sqrt(dx * dx + dy * dy);
        acc += e * e;
        if (per_point) (*per_point)[i] = e;
    }
    return std::sqrt(acc / (double)obj.size());
}

// ================= [1] DLT 线性解 =================
// 归一化图像坐标 (xn, yn) 与 3D 点构成 2N x 12 方程，取 M = A^T A 的最小特征向量
static bool dlt_solve(const std::vector<Vec3>& obj, const std::vector<Vec2>& img,
                      M3 R, Vec3& t) {
    double M[12][12], V[12][12], d[12];
    for (int i = 0; i < 12; ++i)
        for (int j = 0; j < 12; ++j) M[i][j] = 0.0;

    for (size_t i = 0; i < obj.size(); ++i) {
        double X = obj[i].v[0], Y = obj[i].v[1], Z = obj[i].v[2];
        double xn = (img[i].x - g_cx) / g_fx;
        double yn = (img[i].y - g_cy) / g_fy;
        double r1[12] = {X, Y, Z, 1.0, 0, 0, 0, 0, -xn * X, -xn * Y, -xn * Z, -xn};
        double r2[12] = {0, 0, 0, 0, X, Y, Z, 1.0, -yn * X, -yn * Y, -yn * Z, -yn};
        for (int a = 0; a < 12; ++a)
            for (int b = 0; b < 12; ++b) M[a][b] += r1[a] * r1[b] + r2[a] * r2[b];
    }

    eigen_sym(12, M, V, d);

    int imin = 0;
    for (int i = 1; i < 12; ++i)
        if (d[i] < d[imin]) imin = i;

    double P[3][4];
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 4; ++col) P[row][col] = V[row * 4 + col][imin];

    // 归一化图像坐标下 [xn,yn,1] = K^-1 [x,y,1]，故 P 本身就是 [R|t]（尺度自由）
    M3 Rraw;
    Vec3 traw;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) Rraw[i][j] = P[i][j];
        traw.v[i] = P[i][3];
    }

    // DLT 尺度自由：用 Frobenius 范数把 Rraw 归一到旋转矩阵的尺度
    double fro = 0.0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) fro += Rraw[i][j] * Rraw[i][j];
    double c = std::sqrt(fro / 3.0);
    if (c < 1e-12) return false;
    if (det3(Rraw) < 0) c = -c;  // 镜像解，翻回来

    M3 A;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) A[i][j] = Rraw[i][j] / c;
    t.v[0] = traw.v[0] / c;
    t.v[1] = traw.v[1] / c;
    t.v[2] = traw.v[2] / c;

    // ===== [2] 极分解：A -> 最近旋转矩阵 =====
    for (int it = 0; it < 30; ++it) {
        M3 inv, invT, next;
        if (!inv3(A, inv)) return false;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) invT[i][j] = inv[j][i];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) next[i][j] = 0.5 * (A[i][j] + invT[i][j]);
        M3 diff;
        double change = 0.0;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                diff[i][j] = next[i][j] - A[i][j];
                change += diff[i][j] * diff[i][j];
            }
        std::memcpy(A, next, sizeof(M3));
        if (change < 1e-18) break;
    }
    std::memcpy(R, A, sizeof(M3));

    // 若 z 为负（点在相机背后），翻转
    if (t.v[2] < 0) {
        for (int i = 0; i < 3; ++i) {
            t.v[i] = -t.v[i];
            for (int j = 0; j < 3; ++j) R[i][j] = -R[i][j];
        }
    }
    return true;
}

// ================= [3] LM 精修（数值雅可比） =================
static double lm_refine(const std::vector<Vec3>& obj, const std::vector<Vec2>& img,
                        Vec3& rvec, Vec3& tvec, int iters = 40) {
    M3 R;
    rvec_to_R(rvec, R);
    double cost = rmse_of(obj, R, tvec, img);
    double lambda = 1e-4;

    for (int it = 0; it < iters; ++it) {
        // 数值雅可比：6 参数 x 2N 残差
        double J[6][256];  // 6 x (2*N)，N<=128
        int nres = (int)obj.size() * 2;
        if (nres > 256) return cost;
        std::vector<Vec2> base;
        project(obj, R, tvec, base);
        for (int k = 0; k < 6; ++k) {
            double h = (k < 3) ? 1e-7 : 1e-4;
            Vec3 rp = rvec, tp = tvec;
            if (k < 3) rp.v[k] += h;
            else tp.v[k - 3] += h;
            M3 Rp;
            rvec_to_R(rp, Rp);
            std::vector<Vec2> proj;
            project(obj, Rp, tp, proj);
            for (size_t i = 0; i < obj.size(); ++i) {
                // d(proj)/d(param)，只做扰动差，基准残差不能混进来
                J[k][2 * i]     = (proj[i].x - base[i].x) / h;
                J[k][2 * i + 1] = (proj[i].y - base[i].y) / h;
            }
        }

        std::vector<double> res(nres, 0.0);
        {
            std::vector<Vec2> proj;
            project(obj, R, tvec, proj);
            for (size_t i = 0; i < obj.size(); ++i) {
                res[2 * i]     = proj[i].x - img[i].x;
                res[2 * i + 1] = proj[i].y - img[i].y;
            }
        }

        // 正规方程 (J^T J + lambda I) delta = -J^T r
        double H[6][6], g[6];
        for (int a = 0; a < 6; ++a) {
            g[a] = 0.0;
            for (int b = 0; b < 6; ++b) H[a][b] = 0.0;
        }
        for (int k = 0; k < nres; ++k)
            for (int a = 0; a < 6; ++a) {
                g[a] += J[a][k] * res[k];
                for (int b = 0; b < 6; ++b) H[a][b] += J[a][k] * J[b][k];
            }
        for (int a = 0; a < 6; ++a) H[a][a] += lambda * (1.0 + H[a][a]);

        // 6x6 高斯消元（带主元）
        double A6[6][7];
        for (int a = 0; a < 6; ++a) {
            for (int b = 0; b < 6; ++b) A6[a][b] = H[a][b];
            A6[a][6] = -g[a];
        }
        bool ok = true;
        for (int col = 0; col < 6 && ok; ++col) {
            int piv = col;
            for (int r = col + 1; r < 6; ++r)
                if (std::fabs(A6[r][col]) > std::fabs(A6[piv][col])) piv = r;
            if (std::fabs(A6[piv][col]) < 1e-14) { ok = false; break; }
            if (piv != col)
                for (int c = 0; c < 7; ++c) std::swap(A6[piv][c], A6[col][c]);
            for (int r = col + 1; r < 6; ++r) {
                double f = A6[r][col] / A6[col][col];
                for (int c = col; c < 7; ++c) A6[r][c] -= f * A6[col][c];
            }
        }
        if (!ok) { lambda *= 10.0; continue; }
        double delta[6];
        for (int a = 5; a >= 0; --a) {
            double s = A6[a][6];
            for (int b = a + 1; b < 6; ++b) s -= A6[a][b] * delta[b];
            delta[a] = s / A6[a][a];
        }

        Vec3 rn = rvec, tn = tvec;
        for (int i = 0; i < 3; ++i) {
            rn.v[i] += delta[i];
            tn.v[i] += delta[3 + i];
        }
        M3 Rn;
        rvec_to_R(rn, Rn);
        double new_cost = rmse_of(obj, Rn, tn, img);

        if (new_cost < cost) {
            // 相对改进已经小到没有意义就停：否则会一路做无用的拒绝步，把 lambda 乘到 1e6 才退出
            double rel = (cost - new_cost) / (cost > 0.0 ? cost : 1.0);
            rvec = rn; tvec = tn;
            std::memcpy(R, Rn, sizeof(M3));
            cost = new_cost;
            lambda = std::max(lambda / 3.0, 1e-9);
            if (g_debug) std::fprintf(stderr, "[lm] it=%d cost=%.4f rel=%.2e lambda=%.3g\n", it, cost, rel, lambda);
            if (rel < 1e-10) break;
        } else {
            lambda *= 5.0;
            if (g_debug) std::fprintf(stderr, "[lm] it=%d rej cost=%.4f lambda=%.3g\n", it, cost, lambda);
            if (lambda > 1e6) break;
        }
    }
    return cost;
}

// ================= 求解器 =================
static double now_us();
static double median(std::vector<double> v);

struct Pose {
    Vec3 rvec, tvec;
    double rmse;
    double inlier_rmse;
    int inliers;
    double solve_us, refine_us, total_us;
};

static Pose solve(const std::vector<Vec3>& obj, const std::vector<Vec2>& img, bool use_outlier_reject) {
    Pose p;
    double t_all = now_us();  // 整帧计时起点：DLT + LM + 剔点重解全算进来
    double t0 = t_all;

    M3 R;
    Vec3 t, rvec;
    if (!dlt_solve(obj, img, R, t)) {  // [1][2]
        p.rmse = 1e9; p.inliers = 0;
        return p;
    }
    rvec = R_to_rvec(R);
    p.solve_us = now_us() - t0;

    double t1 = now_us();
    lm_refine(obj, img, rvec, t);  // [3]
    p.refine_us = now_us() - t1;

    // [4] 残差剔点：内点重解一轮
    std::vector<Vec3> obj_in;
    std::vector<Vec2> img_in;
    p.inliers = (int)obj.size();
    if (use_outlier_reject) {
        M3 R2;
        rvec_to_R(rvec, R2);
        std::vector<double> per;
        rmse_of(obj, R2, t, img, &per);
        double thr = std::max(3.0, 2.0 * median(per));
        for (size_t i = 0; i < obj.size(); ++i)
            if (per[i] <= thr) {
                obj_in.push_back(obj[i]);
                img_in.push_back(img[i]);
            }
        p.inliers = (int)obj_in.size();
        if (p.inliers >= 6 && p.inliers < (int)obj.size()) {
            M3 R3;
            Vec3 t3;
            if (dlt_solve(obj_in, img_in, R3, t3)) {
                Vec3 rv3 = R_to_rvec(R3);
                lm_refine(obj_in, img_in, rv3, t3);
                rvec = rv3;
                t = t3;
            }
        }
    }

    p.rvec = rvec;
    p.tvec = t;
    {
        M3 R2;
        rvec_to_R(rvec, R2);
        p.rmse = rmse_of(obj, R2, t, img);
        // 全点 rmse 会被外点拉高，内点 rmse 才是位姿本身的拟合质量
        if (!obj_in.empty() && p.inliers > 0 && p.inliers < (int)obj.size())
            p.inlier_rmse = rmse_of(obj_in, R2, t, img_in);
        else
            p.inlier_rmse = p.rmse;
    }
    p.total_us = now_us() - t_all;
    return p;
}

// 中位数
static double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// 计时
static double now_us() {
    using clk = std::chrono::steady_clock;
    return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(
               clk::now().time_since_epoch()).count() / 1000.0;
}

// ================= IO =================
static bool load_points(const std::string& path, std::vector<Vec2>& out) {
    std::ifstream in(path.c_str());
    if (!in) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); return false; }
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream ss(line);
        double x, y;
        if (!(ss >> x >> y)) continue;
        out.push_back(Vec2(x, y));
    }
    if (out.size() != 21) { std::fprintf(stderr, "need 21 points, got %zu\n", out.size()); return false; }
    return true;
}

static bool load_model(const std::string& path, std::vector<Vec3>& out) {
    std::ifstream in(path.c_str());
    if (!in) return false;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream ss(line);
        int id; double x, y, z;
        if (!(ss >> id >> x >> y >> z)) continue;
        out.push_back(Vec3(x, y, z));
    }
    return out.size() == 21;
}

static double pct(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t i = (size_t)std::lround(q * (double)(v.size() - 1));
    return v[std::min(i, v.size() - 1)];
}

int main(int argc, char** argv) {
    std::string points_path = "data/img_points.csv";
    std::string model_path;
    int bench = 0;

    const char* dbg = std::getenv("HAND3D_DEBUG");
    g_debug = (dbg != 0 && dbg[0] != '\0');

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--points") && i + 1 < argc) points_path = argv[++i];
        else if (!std::strcmp(argv[i], "--model") && i + 1 < argc) model_path = argv[++i];
        else if (!std::strcmp(argv[i], "--bench") && i + 1 < argc) bench = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--fx") && i + 1 < argc) g_fx = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--fy") && i + 1 < argc) g_fy = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--cx") && i + 1 < argc) g_cx = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--cy") && i + 1 < argc) g_cy = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--help")) {
            std::printf("usage: hand3d_pnp_pure --points p.csv [--model m.csv] [--bench N] [--fx --fy --cx --cy]\n");
            return 0;
        }
    }

    std::vector<Vec2> img_pts;
    if (!load_points(points_path, img_pts)) return 2;

    std::vector<Vec3> obj_pts;
    if (!model_path.empty() && load_model(model_path, obj_pts)) {
        // 只打印点数：中文路径在 GBK 控制台会乱码，日志里不带路径更干净
        std::fprintf(stderr, "[model] 21 pts loaded from --model\n");
    } else {
        for (int i = 0; i < 21; ++i)
            obj_pts.push_back(Vec3(HAND_MODEL[i][0], HAND_MODEL[i][1], HAND_MODEL[i][2]));
    }

    Pose p = solve(obj_pts, img_pts, true);
    if (p.inliers == 0) {
        std::printf("{\"error\": \"solve failed\"}\n");
        return 3;
    }
    std::printf("{\"rvec\": [%.6f, %.6f, %.6f], \"tvec\": [%.3f, %.3f, %.3f], "
                "\"reproj_rmse_px\": %.3f, \"inlier_rmse_px\": %.3f, \"inliers\": %d, "
                "\"solve_ms\": %.4f, \"refine_ms\": %.4f, \"total_ms\": %.4f, \"backend\": \"pure-cpp11\"}\n",
                p.rvec.v[0], p.rvec.v[1], p.rvec.v[2],
                p.tvec.v[0], p.tvec.v[1], p.tvec.v[2],
                p.rmse, p.inlier_rmse, p.inliers,
                p.solve_us / 1000.0, p.refine_us / 1000.0, p.total_us / 1000.0);

    if (bench > 0) {
        auto bench_run = [&](const char* name, bool reject) {
            std::vector<double> s1, s2, tot;
            for (int i = 0; i < bench; ++i) {
                Pose q = solve(obj_pts, img_pts, reject);
                s1.push_back(q.solve_us); s2.push_back(q.refine_us);
                tot.push_back(q.total_us);  // 整帧耗时，含剔点重解
            }
            std::printf("%-22s solve P50 %7.3f ms | P95 %7.3f ms | total P50 %7.3f ms | P95 %7.3f ms\n",
                        name, pct(s1, 0.50) / 1000.0, pct(s1, 0.95) / 1000.0,
                        pct(tot, 0.50) / 1000.0, pct(tot, 0.95) / 1000.0);
        };
        std::printf("== benchmark, %d iters, 21 pts, %dx%d ==\n", bench, 640, 480);
        bench_run("DLT+LM", false);
        bench_run("DLT+LM+reject", true);
    }
    return 0;
}
