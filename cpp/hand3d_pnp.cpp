// hand3d_pnp.cpp —— hand3d 的 C++ 位姿解算后端（OpenCV）
//
// 输入: 21 个 MediaPipe 关键点像素坐标（data/img_points.csv，21 行 x,y）
// 输出: rvec / tvec / 重投影 RMSE / 内点数 / 耗时（JSON）
//
// 核心只有 30 行（见 solve() 内标注 [CORE]）：EPNP 求初值 -> RANSAC 抗误检 -> LM 细化。
// 手模型默认内置（与 tools/gen_model.py 生成的一致），也可 --model 读外部 csv 覆盖。
//
// 构建 (vcpkg):  vcpkg install opencv4:x64-windows && cmake -B build -DCMAKE_TOOLCHAIN_FILE=%VCPKG_ROOT%/scripts/buildsystems/vcpkg.cmake
// 构建 (官方包):  opencv-4.x-windows.exe 解压后 cmake -B build -DOpenCV_DIR=C:/opencv/build
// 用法:
//   hand3d_pnp.exe --points data/img_points.csv
//   hand3d_pnp.exe --points data/img_points.csv --bench 2000
//   hand3d_pnp.exe --points data/img_points.csv --model data/hand_model.csv

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>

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

// ===== 相机内参（与 data/golden.json 一致；换成你自己的标定结果） =====
static const double FX = 520.0, FY = 520.0, CX = 320.0, CY = 240.0;

// ===== 21 点手部模板 (mm)，与 hand3d/hand_model.py 的 HAND_LANDMARKS_3D 完全一致 =====
static const double HAND_MODEL[21][3] = {
    {0.0, 0.0, 0.0},        {40.0, -25.0, 10.0},   {60.0, -45.0, 15.0},
    {78.0, -62.0, 18.0},    {92.0, -78.0, 20.0},   {55.0, 45.0, 0.0},
    {58.0, 72.0, 5.0},      {60.0, 90.0, 8.0},     {61.0, 105.0, 10.0},
    {20.0, 48.0, 0.0},      {21.0, 78.0, 5.0},     {22.0, 98.0, 8.0},
    {23.0, 115.0, 10.0},    {-12.0, 44.0, 0.0},    {-14.0, 71.0, 5.0},
    {-15.0, 89.0, 8.0},     {-16.0, 104.0, 10.0},  {-42.0, 35.0, 0.0},
    {-45.0, 58.0, 5.0},     {-46.0, 73.0, 8.0},    {-47.0, 86.0, 10.0}};

struct Pose {
    cv::Vec3d rvec, tvec;
    double rmse = 0.0;
    int inliers = 0;
    double solve_us = 0.0, refine_us = 0.0;
};

static double now_us() {
    using clk = std::chrono::steady_clock;
    return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(
               clk::now().time_since_epoch()).count() / 1000.0;
}

static bool load_points(const std::string& path, std::vector<cv::Point2d>& out) {
    std::ifstream in(path);
    if (!in) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); return false; }
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream ss(line);
        double x, y;
        if (!(ss >> x >> y)) continue;
        out.emplace_back(x, y);
    }
    if (out.size() != 21) {
        std::fprintf(stderr, "need 21 points, got %zu\n", out.size());
        return false;
    }
    return true;
}

static bool load_model(const std::string& path, std::vector<cv::Point3d>& out) {
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream ss(line);
        int id; double x, y, z;
        if (!(ss >> id >> x >> y >> z)) continue;
        out.emplace_back(x, y, z);
    }
    return out.size() == 21;
}

static Pose solve(const std::vector<cv::Point3d>& obj, const std::vector<cv::Point2d>& img, cv::Mat& K, bool use_ransac = true) {
    Pose p;
    cv::Mat rvec, tvec, inl;
    double t0 = now_us();

    // [CORE 1/3] EPNP 给出无初值解（PnP 的闭式初值，不依赖上一帧）
    if (use_ransac) {
        // [CORE 2/3] RANSAC 包一层：关键点检测难免有跳点，单点误检会带偏整帧位姿
        cv::solvePnPRansac(obj, img, K, cv::noArray(), rvec, tvec,
                           /*useExtrinsicGuess=*/false, /*iterations=*/100,
                           /*reprojError=*/3.0, /*confidence=*/0.99,
                           inl, cv::SOLVEPNP_EPNP);
    } else {
        cv::solvePnP(obj, img, K, cv::noArray(), rvec, tvec, false, cv::SOLVEPNP_EPNP);
    }
    p.solve_us = now_us() - t0;
    double t1 = now_us();

    // [CORE 3/3] LM 细化：EPNP 是闭式解，精度就靠这一步拉回来
    cv::solvePnPRefineLM(obj, img, K, cv::noArray(), rvec, tvec);
    p.refine_us = now_us() - t1;

    p.rvec = cv::Vec3d(rvec.at<double>(0), rvec.at<double>(1), rvec.at<double>(2));
    p.tvec = cv::Vec3d(tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2));
    p.inliers = inl.empty() ? (int)obj.size() : inl.rows;

    std::vector<cv::Point2d> proj;
    cv::projectPoints(obj, p.rvec, p.tvec, K, cv::noArray(), proj);
    double acc = 0.0;
    for (size_t i = 0; i < proj.size(); ++i) {
        double dx = proj[i].x - img[i].x, dy = proj[i].y - img[i].y;
        acc += dx * dx + dy * dy;
    }
    p.rmse = std::sqrt(acc / (double)proj.size());
    return p;
}

static double pct(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t i = (size_t)std::lround(q * (v.size() - 1));
    return v[std::min(i, v.size() - 1)];
}

static void print_bench(const std::vector<cv::Point3d>& obj,
                        const std::vector<cv::Point2d>& img, cv::Mat& K, int n) {
    auto bench = [&](const char* name, bool ransac) {
        std::vector<double> solve_us, refine_us, total_us;
        for (int i = 0; i < n; ++i) {
            Pose p = solve(obj, img, K, ransac);
            solve_us.push_back(p.solve_us);
            refine_us.push_back(p.refine_us);
            total_us.push_back(p.solve_us + p.refine_us);
        }
        std::printf("%-22s solve P50 %7.3f ms | P95 %7.3f ms | total P50 %7.3f ms | P95 %7.3f ms\n",
                    name, pct(solve_us, 0.50) / 1000.0, pct(solve_us, 0.95) / 1000.0,
                    pct(total_us, 0.50) / 1000.0, pct(total_us, 0.95) / 1000.0);
    };
    std::printf("== benchmark, %d iters, 21 pts, %dx%d ==\n", n, 640, 480);
    bench("EPNP (no RANSAC)", false);
    bench("EPNP+RANSAC+LM", true);
}

int main(int argc, char** argv) {
    std::string points_path = "data/img_points.csv";
    std::string model_path;
    int bench = 0;

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--points") && i + 1 < argc) points_path = argv[++i];
        else if (!std::strcmp(argv[i], "--model") && i + 1 < argc) model_path = argv[++i];
        else if (!std::strcmp(argv[i], "--bench") && i + 1 < argc) bench = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--help")) {
            std::printf("usage: hand3d_pnp --points p.csv [--model m.csv] [--bench N]\n");
            return 0;
        }
    }

    std::vector<cv::Point2d> img_pts;
    if (!load_points(points_path, img_pts)) return 2;

    std::vector<cv::Point3d> obj_pts;
    if (!model_path.empty() && load_model(model_path, obj_pts)) {
        std::fprintf(stderr, "[model] %s\n", model_path.c_str());
    } else {
        for (auto& m : HAND_MODEL) obj_pts.emplace_back(m[0], m[1], m[2]);
    }

    cv::Mat K = (cv::Mat_<double>(3, 3) << FX, 0, CX, 0, FY, CY, 0, 0, 1);

    Pose p = solve(obj_pts, img_pts, K, true);
    std::printf("{\"rvec\": [%.6f, %.6f, %.6f], \"tvec\": [%.3f, %.3f, %.3f], "
                "\"reproj_rmse_px\": %.3f, \"inliers\": %d, \"solve_ms\": %.4f, \"refine_ms\": %.4f}\n",
                p.rvec[0], p.rvec[1], p.rvec[2], p.tvec[0], p.tvec[1], p.tvec[2],
                p.rmse, p.inliers, p.solve_us / 1000.0, p.refine_us / 1000.0);

    if (bench > 0) print_bench(obj_pts, img_pts, K, bench);
    return 0;
}

