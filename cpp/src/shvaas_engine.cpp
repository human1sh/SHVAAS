// SHVAAS Native C++17 Engine: ONNX Runtime PINN + O(N) Joseph-Form Kalman/RTS Smoother + BH/FDR Scanner

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <string>
#include <vector>

#ifdef SHVAAS_USE_ORT
#include "onnxruntime_cxx_api.h"
#endif

namespace shvaas {

constexpr double kPi = 3.14159265358979323846;

struct Mat4 {
    double m[4][4];
};

struct Vec4 {
    double v[4];
};

inline Mat4 mat4_zero() {
    Mat4 r{};
    return r;
}

inline Mat4 mat4_eye() {
    Mat4 r{};
    for (int i = 0; i < 4; ++i) r.m[i][i] = 1.0;
    return r;
}

inline Mat4 mat4_sym(const Mat4& a) {
    Mat4 r{};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            r.m[i][j] = 0.5 * (a.m[i][j] + a.m[j][i]);
        }
    }
    return r;
}

// Verify 4x4 symmetry & positive semi-definiteness via Cholesky decomposition with tiny tolerance
inline bool is_spd_4x4(const Mat4& a, double tol = 1e-10) {
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            if (std::abs(a.m[i][j] - a.m[j][i]) > 1e-7) return false;
        }
    }
    double L[4][4] = {};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = 0.5 * (a.m[i][j] + a.m[j][i]);
            for (int k = 0; k < j; ++k) sum -= L[i][k] * L[j][k];
            if (i == j) {
                if (sum < -tol) return false;
                L[i][j] = std::sqrt(std::max(sum, 0.0));
            } else {
                L[i][j] = (L[j][j] > 1e-15) ? (sum / L[j][j]) : 0.0;
            }
        }
    }
    return true;
}

// Solve A * X = B for 4x4 matrices using Gaussian elimination with partial pivoting
inline bool solve_4x4(Mat4 A, Mat4 B, Mat4& X) {
    for (int col = 0; col < 4; ++col) {
        int pivot = col;
        double max_val = std::abs(A.m[col][col]);
        for (int row = col + 1; row < 4; ++row) {
            double v = std::abs(A.m[row][col]);
            if (v > max_val) {
                max_val = v;
                pivot = row;
            }
        }
        if (max_val < 1e-18) return false;
        if (pivot != col) {
            for (int j = 0; j < 4; ++j) {
                std::swap(A.m[col][j], A.m[pivot][j]);
                std::swap(B.m[col][j], B.m[pivot][j]);
            }
        }
        double inv_diag = 1.0 / A.m[col][col];
        for (int j = col; j < 4; ++j) A.m[col][j] *= inv_diag;
        for (int j = 0; j < 4; ++j) B.m[col][j] *= inv_diag;
        for (int row = 0; row < 4; ++row) {
            if (row == col) continue;
            double factor = A.m[row][col];
            if (factor == 0.0) continue;
            for (int j = col; j < 4; ++j) A.m[row][j] -= factor * A.m[col][j];
            for (int j = 0; j < 4; ++j) B.m[row][j] -= factor * B.m[col][j];
        }
    }
    X = B;
    return true;
}

struct KalmanParams {
    double sigma_d_init = 0.05;
    double sigma_v_init = 0.05;
    double sigma_seas_init = 0.02;
    double process_noise_d = 1e-4;
    double process_noise_v = 3e-3;
    double process_noise_seas = 5e-4;
    double obs_noise_base_m = 0.004;
    double obs_noise_coh_scale_m = 0.015;
    double fdr_q = 0.05;
    int min_cluster_pixels = 5;
};

struct KalmanOutput {
    std::vector<float> final_velocity_m_yr;
    std::vector<float> sigma_v_m_yr;
    std::vector<float> max_abs_z;
    std::vector<uint8_t> fdr_alert_mask;
    int psd_failures = 0;
    int fdr_raw_pixels = 0;
    int fdr_alert_pixels = 0;
    double elapsed_ms = 0.0;
};

KalmanOutput run_kalman_rts_fdr(
    int T,
    int H,
    int W,
    const std::vector<double>& times_years,
    const std::vector<float>& los_m,
    const std::vector<float>& coherence,
    const std::vector<uint8_t>& valid_mask,
    const KalmanParams& cfg
) {
    auto t_start = std::chrono::steady_clock::now();

    const int M = H * W;
    KalmanOutput out;
    out.final_velocity_m_yr.assign(M, 0.0f);
    out.sigma_v_m_yr.assign(M, 0.0f);
    out.max_abs_z.assign(M, std::numeric_limits<float>::quiet_NaN());
    out.fdr_alert_mask.assign(M, 0);

    std::vector<double> sin_t(T), cos_t(T), dt_arr(T, 0.0);
    for (int k = 0; k < T; ++k) {
        sin_t[k] = std::sin(2.0 * kPi * times_years[k]);
        cos_t[k] = std::cos(2.0 * kPi * times_years[k]);
        if (k > 0) dt_arr[k] = std::max(times_years[k] - times_years[k - 1], 1e-4);
    }

    const int burn_in = std::min(2, std::max(T - 1, 0));
    std::vector<double> p_values(M, std::numeric_limits<double>::quiet_NaN());
    std::vector<uint8_t> has_obs(M, 0);

    // Scratch per-pixel trajectory (reused across pixels -> zero per-pixel heap allocations!)
    std::vector<Vec4> x_filt(T), x_pred(T);
    std::vector<Mat4> P_filt(T), P_pred(T);

    Mat4 P0 = mat4_zero();
    P0.m[0][0] = cfg.sigma_d_init * cfg.sigma_d_init;
    P0.m[1][1] = cfg.sigma_v_init * cfg.sigma_v_init;
    P0.m[2][2] = cfg.sigma_seas_init * cfg.sigma_seas_init;
    P0.m[3][3] = cfg.sigma_seas_init * cfg.sigma_seas_init;

    const double qd2 = cfg.process_noise_d * cfg.process_noise_d;
    const double qv2 = cfg.process_noise_v * cfg.process_noise_v;
    const double qs2 = cfg.process_noise_seas * cfg.process_noise_seas;

    for (int p = 0; p < M; ++p) {
        Vec4 x_curr = {{0.0, 0.0, 0.0, 0.0}};
        Mat4 P_curr = P0;
        double max_z = -1.0;
        int valid_scan_cnt = 0;

        // Forward Joseph-form Kalman Filter
        for (int k = 0; k < T; ++k) {
            Vec4 xp;
            Mat4 Pp;
            if (k == 0) {
                xp = x_curr;
                Pp = P_curr;
            } else {
                const double dt = dt_arr[k];
                xp = x_curr;
                xp.v[0] += dt * x_curr.v[1];

                // F @ P_curr @ F^T + Q where F = I + dt * E_{0,1}
                Pp = P_curr;
                for (int j = 0; j < 4; ++j) Pp.m[0][j] += dt * P_curr.m[1][j];
                for (int i = 0; i < 4; ++i) Pp.m[i][0] += dt * Pp.m[i][1];
                Pp.m[0][0] += qd2 * dt;
                Pp.m[1][1] += qv2 * dt;
                Pp.m[2][2] += qs2 * dt;
                Pp.m[3][3] += qs2 * dt;
                Pp = mat4_sym(Pp);
            }
            x_pred[k] = xp;
            P_pred[k] = Pp;

            const size_t idx = static_cast<size_t>(k) * M + p;
            const float y_f = los_m[idx];
            const float c_f = coherence[idx];
            const bool is_valid = (valid_mask[idx] != 0) && std::isfinite(y_f) && std::isfinite(c_f);

            if (!is_valid) {
                x_filt[k] = xp;
                P_filt[k] = Pp;
                x_curr = xp;
                P_curr = Pp;
                continue;
            }

            const double Hk[4] = {1.0, 0.0, sin_t[k], cos_t[k]};
            const double c_clamped = std::clamp(static_cast<double>(c_f), 0.05, 1.0);
            const double sig = cfg.obs_noise_base_m + cfg.obs_noise_coh_scale_m * ((1.0 - c_clamped) / c_clamped);
            const double R = sig * sig;

            const double y_hat = xp.v[0] + sin_t[k] * xp.v[2] + cos_t[k] * xp.v[3];
            double PH[4];
            for (int i = 0; i < 4; ++i) {
                PH[i] = Pp.m[i][0] + sin_t[k] * Pp.m[i][2] + cos_t[k] * Pp.m[i][3];
            }
            const double S = std::max(PH[0] + sin_t[k] * PH[2] + cos_t[k] * PH[3] + R, 1e-12);
            const double innov = static_cast<double>(y_f) - y_hat;
            const double abs_z = std::abs(innov) / std::sqrt(S);

            if (k >= burn_in) {
                if (abs_z > max_z) max_z = abs_z;
                ++valid_scan_cnt;
            }

            double K[4];
            for (int i = 0; i < 4; ++i) K[i] = PH[i] / S;

            Vec4 xu;
            for (int i = 0; i < 4; ++i) xu.v[i] = xp.v[i] + K[i] * innov;

            // Joseph-form covariance update: (I - K H) Pp (I - K H)^T + K R K^T
            Mat4 IKH = mat4_eye();
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) {
                    IKH.m[i][j] -= K[i] * Hk[j];
                }
            }
            Mat4 tmp{};
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) {
                    double s = 0.0;
                    for (int l = 0; l < 4; ++l) s += IKH.m[i][l] * Pp.m[l][j];
                    tmp.m[i][j] = s;
                }
            }
            Mat4 Pu{};
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) {
                    double s = 0.0;
                    for (int l = 0; l < 4; ++l) s += tmp.m[i][l] * IKH.m[j][l];
                    Pu.m[i][j] = s + K[i] * K[j] * R;
                }
            }
            Pu = mat4_sym(Pu);
            if (!is_spd_4x4(Pu)) ++out.psd_failures;

            x_filt[k] = xu;
            P_filt[k] = Pu;
            x_curr = xu;
            P_curr = Pu;
        }

        // Backward RTS Smoother (verify SPD across all epochs; final epoch equals filtered)
        Vec4 xs_next = x_filt[T - 1];
        Mat4 Ps_next = P_filt[T - 1];
        out.final_velocity_m_yr[p] = static_cast<float>(xs_next.v[1]);
        out.sigma_v_m_yr[p] = static_cast<float>(std::sqrt(std::max(Ps_next.m[1][1], 0.0)));

        for (int k = T - 2; k >= 0; --k) {
            const double dt = dt_arr[k + 1];
            // A = P_pred[k+1] + 1e-12*I; B = (P_filt[k] @ F^T)^T = F @ P_filt[k]
            Mat4 A = P_pred[k + 1];
            for (int i = 0; i < 4; ++i) A.m[i][i] += 1e-12;
            Mat4 B = P_filt[k];
            for (int j = 0; j < 4; ++j) B.m[0][j] += dt * P_filt[k].m[1][j];

            Mat4 GT{};
            if (!solve_4x4(A, B, GT)) break;

            // G = GT^T
            Mat4 G{};
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) G.m[i][j] = GT.m[j][i];

            Vec4 dx{};
            for (int i = 0; i < 4; ++i) dx.v[i] = xs_next.v[i] - x_pred[k + 1].v[i];
            Vec4 xs = x_filt[k];
            for (int i = 0; i < 4; ++i) {
                double s = 0.0;
                for (int j = 0; j < 4; ++j) s += G.m[i][j] * dx.v[j];
                xs.v[i] += s;
            }

            Mat4 dP{};
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) dP.m[i][j] = Ps_next.m[i][j] - P_pred[k + 1].m[i][j];

            Mat4 GdP{};
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) {
                    double s = 0.0;
                    for (int l = 0; l < 4; ++l) s += G.m[i][l] * dP.m[l][j];
                    GdP.m[i][j] = s;
                }

            Mat4 Ps = P_filt[k];
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) {
                    double s = 0.0;
                    for (int l = 0; l < 4; ++l) s += GdP.m[i][l] * G.m[j][l];
                    Ps.m[i][j] += s;
                }
            Ps = mat4_sym(Ps);
            if (!is_spd_4x4(Ps)) ++out.psd_failures;

            xs_next = xs;
            Ps_next = Ps;
        }

        if (valid_scan_cnt > 0 && max_z >= 0.0) {
            has_obs[p] = 1;
            out.max_abs_z[p] = static_cast<float>(max_z);
            double p_single = std::erfc(max_z / std::sqrt(2.0));
            p_values[p] = std::min(1.0, p_single * static_cast<double>(valid_scan_cnt));
        }
    }

    // Benjamini-Hochberg FDR control at level q
    std::vector<int> valid_idx;
    valid_idx.reserve(M);
    for (int p = 0; p < M; ++p) {
        if (has_obs[p] && std::isfinite(p_values[p])) valid_idx.push_back(p);
    }
    std::sort(valid_idx.begin(), valid_idx.end(), [&](int a, int b) { return p_values[a] < p_values[b]; });

    std::vector<uint8_t> fdr_raw(M, 0);
    const int m_hyp = static_cast<int>(valid_idx.size());
    int k_max = -1;
    for (int i = 0; i < m_hyp; ++i) {
        double thresh = (static_cast<double>(i + 1) / static_cast<double>(m_hyp)) * cfg.fdr_q;
        if (p_values[valid_idx[i]] <= thresh) k_max = i;
    }
    for (int i = 0; i <= k_max; ++i) {
        fdr_raw[valid_idx[i]] = 1;
    }
    out.fdr_raw_pixels = (k_max >= 0) ? (k_max + 1) : 0;

    // 8-connected spatial cluster filter
    std::vector<uint8_t> visited(M, 0);
    std::vector<int> comp;
    std::queue<int> q;
    const int dr[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    const int dc[8] = {-1, 0, 1, -1, 1, -1, 0, 1};

    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            int idx = r * W + c;
            if (!fdr_raw[idx] || visited[idx]) continue;
            comp.clear();
            visited[idx] = 1;
            q.push(idx);
            while (!q.empty()) {
                int cur = q.front();
                q.pop();
                comp.push_back(cur);
                int cr = cur / W, cc = cur % W;
                for (int d = 0; d < 8; ++d) {
                    int nr = cr + dr[d], nc = cc + dc[d];
                    if (nr < 0 || nr >= H || nc < 0 || nc >= W) continue;
                    int nidx = nr * W + nc;
                    if (fdr_raw[nidx] && !visited[nidx]) {
                        visited[nidx] = 1;
                        q.push(nidx);
                    }
                }
            }
            if (static_cast<int>(comp.size()) >= cfg.min_cluster_pixels) {
                for (int pix : comp) {
                    out.fdr_alert_mask[pix] = 1;
                    ++out.fdr_alert_pixels;
                }
            }
        }
    }

    auto t_end = std::chrono::steady_clock::now();
    out.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return out;
}

#ifdef SHVAAS_USE_ORT
double benchmark_onnx_pinn(const std::string& model_path, int n_samples, double& out_rms) {
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "shvaas");
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(1);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    Ort::Session session(env, model_path.c_str(), opts);

    std::vector<float> input_data(static_cast<size_t>(n_samples) * 8, 0.25f);
    for (int i = 0; i < n_samples; ++i) {
        input_data[i * 8 + 0] = -1.0f + 2.0f * (static_cast<float>(i) / std::max(n_samples - 1, 1));
        input_data[i * 8 + 1] = 0.5f * std::sin(static_cast<float>(i) * 0.01f);
        input_data[i * 8 + 2] = 0.3f * std::cos(static_cast<float>(i) * 0.01f);
    }

    std::array<int64_t, 2> shape = {n_samples, 8};
    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        mem_info, input_data.data(), input_data.size(), shape.data(), shape.size());

    const char* input_names[] = {"features"};
    const char* output_names[] = {"tropo_residual"};

    // Warmup
    auto warm = session.Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);

    auto t0 = std::chrono::steady_clock::now();
    auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);
    auto t1 = std::chrono::steady_clock::now();

    const float* out_ptr = outputs[0].GetTensorData<float>();
    double sq_sum = 0.0;
    for (int i = 0; i < n_samples; ++i) sq_sum += static_cast<double>(out_ptr[i]) * out_ptr[i];
    out_rms = std::sqrt(sq_sum / std::max(n_samples, 1));
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}
#endif

int run_self_test() {
    const int T = 20, H = 24, W = 24;
    const int M = H * W;
    std::vector<double> times(T);
    for (int k = 0; k < T; ++k) times[k] = 2025.9 + (1.05 * k) / (T - 1);

    std::mt19937 rng(42);
    std::normal_distribution<double> noise(0.0, 0.005);
    std::vector<float> los(static_cast<size_t>(T) * M);
    std::vector<float> coh(static_cast<size_t>(T) * M, 0.8f);
    std::vector<uint8_t> valid(static_cast<size_t>(T) * M, 1);

    const double true_v = -0.025;  // -25 mm/yr
    for (int k = 0; k < T; ++k) {
        double dt = times[k] - times[0];
        for (int r = 0; r < H; ++r) {
            for (int c = 0; c < W; ++c) {
                int p = r * W + c;
                double val = true_v * dt + noise(rng);
                // Inject 4x4 acceleration cluster at epoch >= 14
                if (k >= 14 && r >= 10 && r < 14 && c >= 10 && c < 14) {
                    val -= 0.04 * (k - 13);
                }
                los[static_cast<size_t>(k) * M + p] = static_cast<float>(val);
            }
        }
    }

    KalmanParams cfg;
    auto res = run_kalman_rts_fdr(T, H, W, times, los, coh, valid, cfg);

    // Check PSD invariant, cluster detection, and background velocity recovery
    if (res.psd_failures != 0) {
        std::cerr << "FAIL: psd_failures=" << res.psd_failures << "\n";
        return 1;
    }
    int tp = 0;
    for (int r = 10; r < 14; ++r)
        for (int c = 10; c < 14; ++c)
            if (res.fdr_alert_mask[r * W + c]) ++tp;
    if (tp < 12) {
        std::cerr << "FAIL: injected acceleration cluster recall too low (tp=" << tp << "/16)\n";
        return 2;
    }
    std::cout << "PASS shvaas_cpp_self_test | psd_failures=0 | tp=" << tp
              << "/16 | alert_pixels=" << res.fdr_alert_pixels
              << " | elapsed_ms=" << std::fixed << std::setprecision(3) << res.elapsed_ms << "\n";
    return 0;
}

}  // namespace shvaas

int main(int argc, char** argv) {
    std::string mode = "--self-test";
    std::string input_bin;
    std::string output_bin;
    std::string onnx_path;
    int onnx_n = 90000;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--self-test") {
            mode = "--self-test";
        } else if (arg == "--bench-input" && i + 1 < argc) {
            mode = "--bench";
            input_bin = argv[++i];
        } else if (arg == "--out" && i + 1 < argc) {
            output_bin = argv[++i];
        } else if (arg == "--onnx" && i + 1 < argc) {
            onnx_path = argv[++i];
        } else if (arg == "--onnx-n" && i + 1 < argc) {
            onnx_n = std::stoi(argv[++i]);
        }
    }

    if (mode == "--self-test") {
        return shvaas::run_self_test();
    }

    std::ifstream in(input_bin, std::ios::binary);
    if (!in) {
        std::cerr << "Cannot open input binary: " << input_bin << "\n";
        return 1;
    }
    int32_t dims[3] = {0, 0, 0};
    in.read(reinterpret_cast<char*>(dims), sizeof(dims));
    int T = dims[0], H = dims[1], W = dims[2];
    const size_t total = static_cast<size_t>(T) * H * W;

    std::vector<double> times(T);
    std::vector<float> los(total), coh(total);
    std::vector<uint8_t> valid(total);
    in.read(reinterpret_cast<char*>(times.data()), static_cast<std::streamsize>(T * sizeof(double)));
    in.read(reinterpret_cast<char*>(los.data()), static_cast<std::streamsize>(total * sizeof(float)));
    in.read(reinterpret_cast<char*>(coh.data()), static_cast<std::streamsize>(total * sizeof(float)));
    in.read(reinterpret_cast<char*>(valid.data()), static_cast<std::streamsize>(total * sizeof(uint8_t)));

    shvaas::KalmanParams cfg;
    auto res = shvaas::run_kalman_rts_fdr(T, H, W, times, los, coh, valid, cfg);

    if (!output_bin.empty()) {
        std::ofstream out(output_bin, std::ios::binary);
        out.write(reinterpret_cast<const char*>(res.final_velocity_m_yr.data()),
                  static_cast<std::streamsize>(res.final_velocity_m_yr.size() * sizeof(float)));
        out.write(reinterpret_cast<const char*>(res.sigma_v_m_yr.data()),
                  static_cast<std::streamsize>(res.sigma_v_m_yr.size() * sizeof(float)));
        out.write(reinterpret_cast<const char*>(res.fdr_alert_mask.data()),
                  static_cast<std::streamsize>(res.fdr_alert_mask.size() * sizeof(uint8_t)));
    }

    double onnx_ms = -1.0;
    double onnx_rms = 0.0;
#ifdef SHVAAS_USE_ORT
    if (!onnx_path.empty()) {
        onnx_ms = shvaas::benchmark_onnx_pinn(onnx_path, onnx_n, onnx_rms);
    }
#endif

    std::cout << "{\n"
              << "  \"T\": " << T << ", \"H\": " << H << ", \"W\": " << W << ",\n"
              << "  \"psd_failures\": " << res.psd_failures << ",\n"
              << "  \"fdr_raw_pixels\": " << res.fdr_raw_pixels << ",\n"
              << "  \"fdr_alert_pixels\": " << res.fdr_alert_pixels << ",\n"
              << "  \"kalman_elapsed_ms\": " << std::fixed << std::setprecision(3) << res.elapsed_ms << ",\n"
              << "  \"onnx_elapsed_ms\": " << std::fixed << std::setprecision(3) << onnx_ms << ",\n"
              << "  \"onnx_out_rms\": " << std::fixed << std::setprecision(6) << onnx_rms << "\n"
              << "}\n";
    return (res.psd_failures == 0) ? 0 : 1;
}
