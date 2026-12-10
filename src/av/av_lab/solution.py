"""Day 24 · Nhánh AV · Phần bạn tự viết (TODO 1–8 và BONUS).

Mỗi TODO nằm giữa hai dòng ``# BEGIN TODO n`` / ``# END TODO n``. Chỉ sửa phần thân giữa hai dòng
đó; chữ ký hàm, docstring và tên hàm giữ nguyên vì ``scaffold.py``, ``experiments.py`` và bộ test gọi
đúng các tên này.

Quy ước dùng chung:

* trạng thái mục tiêu ``x4 = [x, y, vx, vy]`` trong hệ toạ độ thế giới (mô hình vận tốc không đổi, CV);
* tư thế xe ego ``ego = (ex, ey, eyaw, evx, evy)`` (vị trí, hướng, vận tốc trong hệ thế giới);
* radar đo ``[r, bearing, range_rate]``, camera đo ``[r, bearing]``; bearing đo so với hướng xe ego,
  dương ngược chiều kim đồng hồ, luôn gói về ``[-pi, pi)``;
* dự đoán quỹ đạo cho 12 thời điểm 0.5, 1.0, …, 6.0 s (``HORIZONS``).

Chỉ dùng NumPy (và các hàm tiện ích có sẵn trong ``avsim``).
"""
from __future__ import annotations

import copy
import math

import numpy as np

from avsim.assign import hungarian_numpy
from avsim.metrics import chi2_ppf

__all__ = [
    "HORIZONS", "wrap_angle",
    "cv_transition", "process_noise",
    "h_polar", "H_polar", "joseph_update",
    "nis_statistic", "nis_consistency", "innovation_whiteness",
    "gate_and_associate",
    "estimate_time_offset",
    "predict_cv", "estimate_turn_rate", "predict_ctrv",
    "predict_multimodal", "brier_min_fde",
    "diagnose",
    "ci_fuse", "oosm_reprocess", "cusum",
]

HORIZONS = np.arange(1, 13) * 0.5  # 0.5 … 6.0 s


def wrap_angle(a):
    """Gói góc (rad) về ``[-pi, pi)``; nhận số hoặc mảng."""
    return (np.asarray(a, float) + math.pi) % (2 * math.pi) - math.pi


# =============================================================================== TODO 1
def cv_transition(dt: float) -> np.ndarray:
    """Ma trận chuyển trạng thái F (4×4) của mô hình vận tốc không đổi sau bước ``dt`` giây.

    ``x_{k+1} = F x_k`` với ``x = [x, y, vx, vy]``.
    """
    # BEGIN TODO 1
    F = np.eye(4)
    F[:2, 2:] = dt * np.eye(2)
    return F
    # END TODO 1


def process_noise(dt: float, sigma_a: float) -> np.ndarray:
    """Nhiễu quá trình Q (4×4) của mô hình gia tốc trắng rời rạc.

    Gia tốc là nhiễu trắng độ lệch chuẩn ``sigma_a`` (m/s²) trên mỗi trục, giữ không đổi trong bước
    ``dt``. Với ``q = sigma_a²``: khối vị trí ``q dt⁴/4``, khối chéo vị trí–vận tốc ``q dt³/2``,
    khối vận tốc ``q dt²``; hai trục x, y độc lập. Q phải đối xứng và nửa xác định dương.
    """
    # BEGIN TODO 1
    G = np.vstack((0.5 * dt**2 * np.eye(2), dt * np.eye(2)))
    return sigma_a**2 * (G @ G.T)
    # END TODO 1


# =============================================================================== TODO 2
def h_polar(x4, ego, m: int = 3) -> np.ndarray:
    """Phép đo dự đoán của radar (``m = 3``) hoặc camera (``m = 2``) cho trạng thái ``x4``.

    Returns:
        ``[r, bearing, range_rate][:m]`` với ``r`` khoảng cách ego–mục tiêu, ``bearing`` góc nhìn so với
        hướng xe ego (đã gói về ``[-pi, pi)``), ``range_rate`` vận tốc tương đối chiếu lên đường ngắm.
    """
    # BEGIN TODO 2
    dx, dy = x4[0] - ego[0], x4[1] - ego[1]
    r = math.hypot(dx, dy)
    bearing = wrap_angle(math.atan2(dy, dx) - ego[2])
    radial_speed = ((x4[2] - ego[3]) * dx + (x4[3] - ego[4]) * dy) / max(r, 1e-9)
    return np.array([r, bearing, radial_speed])[:m]
    # END TODO 2


def H_polar(x4, ego, m: int = 3) -> np.ndarray:
    """Jacobian ``∂h/∂x`` (m×4) của :func:`h_polar` tại ``x4`` (đạo hàm giải tích, không sai phân)."""
    # BEGIN TODO 2
    delta = np.asarray(x4[:2]) - ego[:2]
    relative_velocity = np.asarray(x4[2:]) - ego[3:]
    r = max(math.hypot(*delta), 1e-9)
    direction = delta / r
    H = np.zeros((3, 4))
    H[0, :2] = direction
    H[1, :2] = np.array([-direction[1], direction[0]]) / r
    H[2, :2] = (relative_velocity - direction * (direction @ relative_velocity)) / r
    H[2, 2:] = direction
    return H[:m]
    # END TODO 2


def joseph_update(x, P, z, z_hat, H, R, angle_index=1):
    """Một bước cập nhật EKF dạng Joseph.

    Args:
        x: Trạng thái trước cập nhật ``(n,)``.
        P: Hiệp phương sai trước cập nhật ``(n, n)``.
        z: Phép đo ``(m,)``.
        z_hat: Phép đo dự đoán ``h(x)`` ``(m,)``.
        H: Jacobian ``(m, n)``.
        R: Hiệp phương sai nhiễu đo ``(m, m)``.
        angle_index: Chỉ số thành phần góc trong phép đo cần gói về ``[-pi, pi)`` (``None`` nếu không có).

    Returns:
        ``(x_new, P_new, nu, S)``: trạng thái và hiệp phương sai sau cập nhật, innovation ``nu = z − z_hat``
        (đã gói góc) và hiệp phương sai innovation ``S = H P Hᵀ + R``. ``P_new`` phải đối xứng.
    """
    # BEGIN TODO 2
    nu = np.asarray(z, float) - z_hat
    if angle_index is not None:
        nu[angle_index] = wrap_angle(nu[angle_index])
    PHt = P @ H.T
    S = H @ PHt + R
    gain = np.linalg.solve(S, PHt.T).T
    residual = np.eye(len(x)) - gain @ H
    covariance = residual @ P @ residual.T + gain @ R @ gain.T
    return x + gain @ nu, (covariance + covariance.T) / 2, nu, S
    # END TODO 2


# =============================================================================== TODO 3
def nis_statistic(nu, S) -> float:
    """Normalised innovation squared ``nuᵀ S⁻¹ nu`` (giải hệ, không nghịch đảo ma trận)."""
    # BEGIN TODO 3
    return float(nu @ np.linalg.solve(S, nu))
    # END TODO 3


def nis_consistency(nis, dof: int, alpha: float = 0.05) -> dict:
    """Kiểm tra một chuỗi NIS có phù hợp phân phối χ²(``dof``) không.

    Returns:
        dict ``mean`` (trung bình NIS), ``mean_per_dof`` (= mean/dof, kỳ vọng ≈ 1), ``lo``/``hi`` (biên
        hai phía mức ``alpha`` cho MỘT giá trị NIS, ví dụ dof = 2: [0.051, 7.378]), ``frac_inside`` (tỉ lệ
        giá trị nằm trong ``[lo, hi]``, kỳ vọng ≈ 1 − alpha) và ``n``. Bỏ qua giá trị NaN.
    """
    # BEGIN TODO 3
    values = np.asarray(nis, float).ravel()
    values = values[np.isfinite(values)]
    lo, hi = chi2_ppf(alpha / 2, dof), chi2_ppf(1 - alpha / 2, dof)
    mean = float(values.mean()) if values.size else math.nan
    fraction = float(np.mean((values >= lo) & (values <= hi))) if values.size else math.nan
    return {"mean": mean, "mean_per_dof": mean / dof, "lo": lo, "hi": hi,
            "frac_inside": fraction, "n": values.size}
    # END TODO 3


def innovation_whiteness(nu, max_lag: int = 20) -> dict:
    """Kiểm tra innovation (chuẩn hoá, một chiều, theo thứ tự thời gian của MỘT track) có trắng không.

    Tự tương quan mẫu chuẩn hoá ``rho[k] = Σ e_t e_{t+k} / Σ e_t²`` (sau khi trừ trung bình) cho
    ``k = 1..max_lag``; với chuỗi trắng dài ``N``, mỗi ``rho[k]`` nằm trong ``±1.96/√N`` với xác suất ≈ 95 %.

    Returns:
        dict ``rho (max_lag,)``, ``bound``, ``n_outside`` (số lag vượt biên), ``white`` (``False`` khi
        ``n_outside >= 4`` trên 20 lag; tổng quát: ``n_outside >= ceil(0.2 · max_lag)``).
    """
    # BEGIN TODO 3
    values = np.asarray(nu, float).ravel()
    values = values[np.isfinite(values)]
    n = len(values)
    rho = np.zeros(max_lag)
    bound = 1.96 / math.sqrt(n) if n else math.inf
    if n:
        centered = values - values.mean()
        energy = centered @ centered
        if energy > 0:
            for lag in range(1, min(n, max_lag + 1)):
                rho[lag - 1] = centered[:-lag] @ centered[lag:] / energy
    n_outside = int(np.count_nonzero(np.abs(rho) > bound))
    return {"rho": rho, "bound": bound, "n_outside": n_outside,
            "white": max_lag == 0 or n_outside < math.ceil(0.2 * max_lag)}
    # END TODO 3


# =============================================================================== TODO 4
def gate_and_associate(cost, gate: float):
    """Gating χ² rồi ghép tối ưu (Hungarian) giữa track và phép đo.

    Args:
        cost: ``(n_tracks, n_meas)`` khoảng cách Mahalanobis bình phương (có thể chứa ``inf``).
        gate: Ngưỡng chấp nhận, ví dụ ``chi2_ppf(0.99, m)`` (9.21 với m = 2, 11.34 với m = 3).

    Returns:
        ``(pairs, unmatched_tracks, unmatched_meas)``: ``pairs`` là list ``(i_track, j_meas)``, chỉ gồm cặp
        có ``cost <= gate``; một cặp bị loại vì gate thì cả hai phía đều thành "chưa ghép". Ma trận có thể
        không vuông hoặc rỗng. Dùng ``avsim.assign.hungarian_numpy`` (không cần SciPy).
    """
    # BEGIN TODO 4
    cost = np.asarray(cost, float)
    n_tracks, n_meas = cost.shape
    allowed = np.isfinite(cost) & (cost <= gate)
    if not np.any(allowed):
        return [], list(range(n_tracks)), list(range(n_meas))
    # Một cặp vi phạm gate đắt hơn mọi thay đổi chi phí ở các cặp hợp lệ.
    scale = max(1.0, float(np.max(np.abs(cost[allowed]))))
    penalty = 2 * min(n_tracks, n_meas) + 1
    finite_cost = np.full(cost.shape, penalty, dtype=float)
    finite_cost[allowed] = cost[allowed] / scale
    tracks, measurements = hungarian_numpy(finite_cost)
    pairs = [(int(i), int(j)) for i, j in zip(tracks, measurements) if allowed[i, j]]
    matched_tracks = {i for i, _ in pairs}
    matched_measurements = {j for _, j in pairs}
    return (pairs, sorted(set(range(n_tracks)) - matched_tracks),
            sorted(set(range(n_meas)) - matched_measurements))
    # END TODO 4


# =============================================================================== TODO 5
def estimate_time_offset(run, taus=None) -> dict:
    """Ước lượng độ trễ thêm ``tau`` (s) của một cảm biến bằng cách quét NIS.

    Args:
        run: Hàm ``run(tau) -> array`` trả về các giá trị NIS/dof của cảm biến cần kiểm tra (được giám sát
            thụ động, không kéo track) sau khi đã trừ ``tau`` khỏi time stamp của nó. ``scaffold.nis_scan_runner``
            tạo sẵn hàm này từ dữ liệu.
        taus: Các giá trị thử (s); mặc định 0, 0.05, …, 0.6.

    Returns:
        dict ``tau`` (ước lượng), ``taus`` và ``score`` (thống kê đã dùng cho từng ``tau``).

    Ý tưởng: dữ liệu cũ nhưng mang time stamp hiện tại làm mục tiêu trông như ở vị trí cũ, nên NIS lớn;
    trừ đúng ``tau`` thì innovation nhỏ nhất. Chọn ``tau`` cực tiểu hoá thống kê, rồi tinh chỉnh bằng
    parabol qua ba điểm quanh cực tiểu.
    """
    # BEGIN TODO 5
    grid = np.linspace(0.0, 0.6, 13) if taus is None else np.unique(np.asarray(taus, float))
    if not grid.size:
        raise ValueError("Cần ít nhất một offset ứng viên")
    score = np.full(grid.shape, np.inf)
    for index, tau in enumerate(grid):
        values = np.asarray(run(float(tau)), float)
        values = values[np.isfinite(values)]
        if values.size:
            score[index] = values.mean()
    best = int(np.argmin(score))
    tau = grid[best]
    if 0 < best < len(grid) - 1:
        neighbors = slice(best - 1, best + 2)
        if np.isfinite(score[neighbors]).all():
            offset = grid[neighbors] - tau
            quadratic, linear, _ = np.polyfit(offset, score[neighbors], 2)
            if quadratic > 0:
                vertex = -linear / (2 * quadratic)
                if offset[0] <= vertex <= offset[-1]:
                    tau += vertex
    return {"tau": float(tau), "taus": grid, "score": score}
    # END TODO 5


# =============================================================================== TODO 6
def predict_cv(x4, times=HORIZONS) -> np.ndarray:
    """Dự đoán vận tốc không đổi: vị trí ``(H, 2)`` tại các thời điểm ``times``."""
    # BEGIN TODO 6
    return np.asarray(x4[:2]) + np.asarray(times, float)[:, None] * x4[2:]
    # END TODO 6


def estimate_turn_rate(vel_hist, dt: float, window: float = 1.0) -> float:
    """Tốc độ quay ω (rad/s) từ lịch sử vận tốc ``(n, 2)`` cách nhau ``dt`` giây.

    Lấy thay đổi hướng (đã gói góc) giữa mẫu cuối và mẫu cách đó ``window`` giây, chia cho thời gian.
    Trả 0 khi lịch sử quá ngắn hoặc một trong hai tốc độ < 1 m/s (hướng không xác định).
    """
    # BEGIN TODO 6
    steps = max(1, round(window / dt))
    if len(vel_hist) <= steps:
        return 0.0
    start, end = vel_hist[-steps - 1], vel_hist[-1]
    if min(math.hypot(*start), math.hypot(*end)) < 1:
        return 0.0
    heading_change = wrap_angle(math.atan2(end[1], end[0]) - math.atan2(start[1], start[0]))
    return float(heading_change / (steps * dt))
    # END TODO 6


def predict_ctrv(x4, omega: float, tau: float = 3.0, times=HORIZONS) -> np.ndarray:
    """Dự đoán tốc độ quay và vận tốc không đổi (CTRV), ω giảm dần với hằng số thời gian ``tau``.

    Hướng ``yaw(t) = yaw0 + ω·tau·(1 − e^{−t/tau})`` (``tau = inf`` là CTRV sách giáo khoa), tốc độ giữ
    nguyên; tích phân số bước 0.05 s (điểm giữa). Với ω = 0 kết quả trùng :func:`predict_cv`.

    Returns:
        ``(H, 2)`` vị trí.
    """
    # BEGIN TODO 6
    times = np.asarray(times, float)
    if omega == 0 or times.size == 0:
        return predict_cv(x4, times)
    # Gộp mọi mốc đầu ra vào lưới tích phân để dừng đúng cả ở mốc không chia hết cho 0,05 s.
    grid = np.unique(np.r_[np.arange(0.0, times.max(), 0.05), 0.0, times])
    dt = np.diff(grid)
    midpoint = grid[:-1] + dt / 2
    turn_time = midpoint if math.isinf(tau) else -tau * np.expm1(-midpoint / tau)
    yaw = math.atan2(x4[3], x4[2]) + omega * turn_time
    displacement = math.hypot(*x4[2:]) * dt[:, None] * np.column_stack((np.cos(yaw), np.sin(yaw)))
    trajectory = np.vstack((np.zeros(2), np.cumsum(displacement, axis=0)))
    return np.asarray(x4[:2]) + trajectory[np.searchsorted(grid, times)]
    # END TODO 6


# =============================================================================== TODO 7
def predict_multimodal(x4, road, times=HORIZONS, t_change: float = 3.5, prior=(0.8, 0.1, 0.1),
                       v_lat: float = 0.6, sigma_vd: float = 0.4):
    """Ba mode bám làn: giữ làn, đổi sang làn trái, đổi sang làn phải.

    Chiếu ``x4`` lên đường (``road.project`` → ``s, d, ryaw``), tách vận tốc dọc ``vs`` và ngang ``vd``.
    Mỗi mode đi dọc đường với ``s + vs·t`` và dịch ngang theo đa thức bậc 5 (smoothstep
    ``u³(10 − 15u + 6u²)``, ``u = min(t/T, 1)``) từ ``d`` hiện tại tới tâm làn đích:

    * mode 0 giữ làn: tâm làn hiện tại, ``T = 2`` s;
    * mode 1 đổi trái (làn chỉ số lớn hơn, ``d`` dương hơn), ``T = t_change``;
    * mode 2 đổi phải, ``T = t_change``.

    Xác suất: ``prior`` nhân với hợp lý Gauss của ``vd`` (trung bình 0, ``+v_lat``, ``−v_lat``; độ lệch
    ``sigma_vd``), rồi chuẩn hoá. Làn không tồn tại có xác suất 0 (mode đó trùng mode giữ làn).

    Returns:
        ``(modes (3, H, 2), prob (3,))`` với ``prob.sum() == 1``.
    """
    # BEGIN TODO 7
    times = np.asarray(times, float)
    s, d, heading = road.project(*x4[:2])
    tangent = np.array([math.cos(heading), math.sin(heading)])
    normal = np.array([-tangent[1], tangent[0]])
    vs, vd = tangent @ x4[2:], normal @ x4[2:]
    lane = int(road.lane_index(d))
    lanes = lane + np.array([0, 1, -1])
    valid = (lanes >= 0) & (lanes < road.lanes)
    target_d = road.lane_d(np.where(valid, lanes, lane))
    duration = np.where(valid & (np.arange(3) != 0), t_change, 2.0)
    u = np.clip(times[None, :] / duration[:, None], 0.0, 1.0)
    smoothstep = u**3 * (10 - 15 * u + 6 * u**2)
    lateral = d + (target_d[:, None] - d) * smoothstep
    longitudinal = np.broadcast_to(s + vs * times, lateral.shape)
    x, y, _ = road.to_xy(longitudinal, lateral)
    prob = np.zeros(3)
    allowed = valid & (np.asarray(prior) > 0)
    if np.any(allowed):
        log_weight = (np.log(np.asarray(prior)[allowed])
                      - 0.5 * ((vd - np.array([0.0, v_lat, -v_lat])[allowed]) / sigma_vd)**2)
        weights = np.exp(log_weight - np.max(log_weight))
        prob[allowed] = weights / weights.sum()
    else:
        prob[0] = 1.0
    return np.stack((x, y), axis=-1), prob
    # END TODO 7


def brier_min_fde(modes, prob, gt) -> dict:
    """minFDE và brier-minFDE của một dự đoán đa mode.

    Args:
        modes: ``(M, H, 2)``.
        prob: ``(M,)`` xác suất các mode.
        gt: ``(H, 2)`` quỹ đạo thật.

    Returns:
        dict ``min_fde`` (sai số điểm cuối nhỏ nhất qua các mode), ``best`` (chỉ số mode đó) và
        ``brier_min_fde = min_fde + (1 − p_best)²``. Đổi xác suất thì brier đổi, minFDE không đổi.
    """
    # BEGIN TODO 7
    error = np.linalg.norm(np.asarray(modes)[:, -1, :] - np.asarray(gt)[-1], axis=1)
    best = int(np.argmin(error))
    min_fde = float(error[best])
    return {"min_fde": min_fde, "best": best,
            "brier_min_fde": min_fde + (1.0 - float(prob[best]))**2}
    # END TODO 7


# =============================================================================== TODO 8
def diagnose(meas: dict, rows: dict) -> dict:
    """Tìm cảm biến lỗi, loại lỗi và thời điểm bắt đầu.

    Args:
        meas: Luồng đo (``t``, ``sensor`` …) từ ``Scenario.measurements()``.
        rows: Innovation "bỏ-một-cảm-biến" (leave-one-out) theo mã cảm biến 0/1/2, do
            ``scaffold.loo_innovations`` tạo: mỗi phần tử là dict ``t (n,)`` (đã sắp xếp), ``nu (n, m)``
            innovation thô, ``sd (n, m)`` độ lệch chuẩn dự đoán, ``g (n, m)`` đạo hàm theo thời gian của
            phép đo dự đoán (dữ liệu cũ ``tau`` giây ≈ ``z_hat + tau·g``), ``z_hat (n, m)``.

    Returns:
        dict ``sensor`` (``'lidar' | 'radar' | 'camera'``), ``type`` (``'bias' | 'latency' | 'dropout'``),
        ``onset`` (s), ``score`` (> 1 là có lỗi), ``code`` (0/1/2), ``estimate`` (bias: dict ``bias (3,)``
        + ``scale``; latency: ``tau`` giây; dropout: ``None``) và ``candidates`` (mọi giả thuyết vượt ngưỡng,
        điểm giảm dần).

    Gợi ý thuật toán:

    1. dropout: khoảng trống > 1 s giữa hai time stamp liên tiếp của một cảm biến;
    2. với từng cảm biến, chuẩn hoá ``nn = nu/sd`` và ``gn = g/sd``; với mỗi onset ứng viên ``i`` (dùng
       tổng tích luỹ ngược) tính thống kê GLR "bias" ``|Σ nn|²/n`` và "latency" ``(Σ gn·nn)²/Σ|gn|²``
       (chỉ khi ``tau = Σ gn·nn / Σ|gn|²`` nằm trong (0.1, 1) s); chia cho ngưỡng báo động giả để được
       ``score``; lấy giả thuyết điểm cao nhất.
    """
    # BEGIN TODO 8
    names = ("lidar", "radar", "camera")
    candidates = []
    stamp = np.asarray(meas["t"])
    sensor = np.asarray(meas["sensor"])
    for code, name in enumerate(names):
        times = np.unique(stamp[sensor == code])
        gaps = np.diff(times)
        missing = np.flatnonzero(gaps > 1.0)
        if missing.size:
            cadence = float(np.median(gaps[gaps <= 1.0])) if np.any(gaps <= 1.0) else 0.0
            candidates.append({"sensor": name, "code": code, "type": "dropout",
                               "onset": float(times[missing[0]] + cadence),
                               "score": float(4 * np.sum(gaps[missing])), "estimate": None})

        data = rows.get(code)
        if data is None or len(data["t"]) < 20:
            continue
        t, nu, sd, g = (np.asarray(data[key], float) for key in ("t", "nu", "sd", "g"))
        good = np.isfinite(t) & np.all(np.isfinite(nu) & np.isfinite(sd) & (sd > 0) & np.isfinite(g), axis=1)
        t, nu, sd, g = t[good], nu[good], sd[good], g[good]
        if len(t) < 20:
            continue

        # Dùng cùng các tổng đuôi để thử mọi thời điểm bắt đầu lỗi.
        nn, gn = nu / sd, g / sd
        count = np.arange(len(t), 0, -1)
        eligible = (count >= 20) & (t[-1] - t >= 1.0)
        total = np.cumsum(nn[::-1], axis=0)[::-1]
        bias_gain = np.sum(total**2, axis=1) / count
        scale = np.ones(len(t))
        if code == 2:
            # Range của camera có thể bị nhân hệ số, trong khi bearing bị cộng lệch.
            model = np.asarray(data["z_hat"])[good, 0] / sd[:, 0]
            cross = np.cumsum((model * nn[:, 0])[::-1])[::-1]
            energy = np.cumsum((model**2)[::-1])[::-1]
            scale_delta = cross / np.maximum(energy, 1e-12)
            scale_gain = cross * scale_delta
            use_scale = (scale_gain > total[:, 0]**2 / count) & (np.abs(scale_delta) < 0.5)
            bias_gain[use_scale] += (scale_gain - total[:, 0]**2 / count)[use_scale]
            scale[use_scale] += scale_delta[use_scale]

        cross = np.cumsum(np.sum(gn * nn, axis=1)[::-1])[::-1]
        energy = np.cumsum(np.sum(gn**2, axis=1)[::-1])[::-1]
        tau = cross / np.maximum(energy, 1e-12)
        bias_scores = np.where(eligible, bias_gain / 40.0, 0.0)
        latency_scores = np.where(eligible & (tau > 0.1) & (tau < 1.0), cross * tau / 35.0, 0.0)

        for fault, scores in (("bias", bias_scores), ("latency", latency_scores)):
            i = int(np.argmax(scores))
            if scores[i] <= 1:
                continue
            estimate = float(tau[i])
            signal = np.sum(nn[i:] * gn[i:], axis=1) if fault == "latency" else nn[i:] @ total[i]
            # Tự tương quan của phần dư chiếu lên dấu hiệu lỗi là thông tin hỗ trợ,
            # còn ngưỡng quyết định dựa trên độ mạnh của GLR.
            white = innovation_whiteness(signal)
            if fault == "bias":
                weight = 1.0 / sd[i:]**2
                bias = np.zeros(3)
                bias[:nn.shape[1]] = np.sum(nu[i:] * weight, axis=0) / np.sum(weight, axis=0)
                if scale[i] != 1.0:
                    bias[0] = 0.0
                estimate = {"bias": bias.tolist(), "scale": float(scale[i])}
            candidates.append({"sensor": name, "type": fault, "onset": float(t[i]),
                               "score": float(scores[i]), "code": code, "estimate": estimate,
                               "white": white["white"]})

    candidates.sort(key=lambda candidate: (-candidate["score"], candidate.get("white", True)))
    best = candidates[0] if candidates else {"sensor": None, "type": None, "onset": None,
                                              "score": 0, "code": None, "estimate": None}
    return {**best, "candidates": candidates}
    # END TODO 8


# =============================================================================== BONUS
def ci_fuse(xa, Pa, xb, Pb, n_grid: int = 101):
    """Covariance intersection (B1): hợp nhất hai ước lượng có tương quan chưa biết.

    ``P⁻¹ = ω Pa⁻¹ + (1 − ω) Pb⁻¹``, ``x = P (ω Pa⁻¹ xa + (1 − ω) Pb⁻¹ xb)``, chọn ``ω ∈ [0, 1]`` cực tiểu
    ``trace(P)`` (lưới ``n_grid`` điểm).

    Returns:
        ``(x, P, omega)``.
    """
    # BEGIN BONUS
    identity = np.eye(len(xa))
    information_a = np.linalg.solve(Pa, identity)
    information_b = np.linalg.solve(Pb, identity)
    best_trace = math.inf
    for weight in np.linspace(0.0, 1.0, n_grid):
        information = weight * information_a + (1 - weight) * information_b
        covariance = np.linalg.solve(information, identity)
        trace = np.trace(covariance)
        if trace < best_trace:
            best_trace = trace
            best_covariance = covariance
            omega = float(weight)
    information_state = omega * (information_a @ xa) + (1 - omega) * (information_b @ xb)
    return best_covariance @ information_state, (best_covariance + best_covariance.T) / 2, omega
    # END BONUS


def oosm_reprocess(history: list, scan: tuple):
    """Xử lý phép đo đến muộn (B2) bằng cách sắp xếp lại và chạy lại.

    Args:
        history: List các mục ``(t, sensor, z, ego, snapshot)`` đã xử lý, tăng dần theo ``t``;
            ``snapshot`` là bản sao tracker NGAY TRƯỚC khi xử lý mục đó.
        scan: ``(t, sensor, z, ego)`` của phép đo đến muộn (``t`` nhỏ hơn thời điểm hiện tại của tracker).

    Returns:
        ``(tracker, new_history)``: tracker sau khi đã chạy lại từ snapshot trước ``t`` với ``scan`` chèn
        đúng thứ tự, và lịch sử mới (snapshot được tạo lại cho các mục đã chạy lại). Dùng
        ``copy.deepcopy`` để sao tracker; mỗi mục chạy bằng ``tracker.predict(t)`` rồi
        ``tracker.update(sensor, t, z, ego)``.
    """
    # BEGIN BONUS
    if not history or not history[0][0] <= scan[0] < history[-1][0]:
        raise ValueError("Số đo muộn phải thuộc khoảng thời gian còn trong lịch sử")
    index = next(i for i, entry in enumerate(history) if entry[0] > scan[0])
    tracker = copy.deepcopy(history[index][4])
    new_history = list(history[:index])
    for t, sensor, z, ego in [scan] + [entry[:4] for entry in history[index:]]:
        new_history.append((t, sensor, z, ego, copy.deepcopy(tracker)))
        tracker.predict(t)
        tracker.update(sensor, t, z, ego)
    return tracker, new_history
    # END BONUS


def cusum(s, nu: float = 1.5, h: float = 4.5):
    """CUSUM một phía (B3): ``g_k = max(0, g_{k-1} + s_k − nu)``, báo động khi ``g_k > h``.

    Args:
        s: Chuỗi thống kê (ví dụ NIS/dof theo thời gian).
        nu: Độ trôi cho phép (lớn hơn trung bình lúc bình thường, ≈ 1).
        h: Ngưỡng báo động (≈ 4–5).

    Returns:
        ``(g (n,), alarm_index)``; ``alarm_index`` là ``None`` nếu không báo động.
    """
    # BEGIN BONUS
    scores = np.asarray(s, float)
    g = np.empty_like(scores)
    running = 0.0
    for i, score in enumerate(scores):
        running = max(0.0, running + score - nu)
        g[i] = running
    crossings = np.flatnonzero(g > h)
    return g, int(crossings[0]) if crossings.size else None
    # END BONUS
