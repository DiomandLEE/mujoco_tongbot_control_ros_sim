#!/usr/bin/env python3
"""
从 control_results.npz 读取并绘图（交互式显示）。
每一组（base / kinova / dynamic / articulate）在一张“大图”内：
- 每个变量有两行子图：上行显示 实际 vs 期望， 下行显示 误差 (desired - actual)。
单位转换：
- base / dynamic: m -> cm
- kinova / articulate: rad -> deg
使用方法：修改 npz_path 变量为你的 control_results.npz 路径，运行 python3 test_plot_with_errors.py
这个和test_plot_ros_sim2_npz.py的区别是：不显示图像，只保存
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

#

# ========== 配置（在代码内直接设置，不通过命令行）
# 是否保存图像（同时会显示）
SAVE_FIGS = True
# 保存到的基目录，若为 None 则使用 npz 文件所在目录
OUT_BASE_DIR = None
# 是否在保存目录名中使用时间戳
USE_TIMESTAMP_DIR = True
# ==========

# ====== 修改这里的路径为你的 npz 文件位置 ======
npz_path = "/home/diamondlee/MuJoCo_ws/test_git_ur5_ridgeback/mujoco-ur5-model/mujoco_ros_sim2_results/20250826_200444/control_results.npz"
# ==================================================

def safe_get(d, key):
    return d[key] if key in d.files else None

def ensure_2d(a):
    if a is None:
        return None
    a = np.asarray(a)
    if a.ndim == 1:
        return a.reshape((-1, 1))
    return a

def plot_group(title, times, actual, desired, recorded_error, labels, unit_label, save_dir=None):
    """
    更友好的子图布局：将每个变量的 "实际/期望" 与 "误差" 放在两行，变量沿水平方向排列。
    如果变量过多会分页（每页最多 4 列）。
    """
    if actual is None and desired is None and recorded_error is None:
        return
    A = ensure_2d(actual) if actual is not None else None
    D = ensure_2d(desired) if desired is not None else None
    E_saved = ensure_2d(recorded_error) if recorded_error is not None else None

    M = 0
    if A is not None:
        M = A.shape[1]
    elif D is not None:
        M = D.shape[1]
    elif E_saved is not None:
        M = E_saved.shape[1]
    if M == 0:
        return

    # 每页最大列数
    max_cols = 4
    ncols = min(max_cols, M)
    pages = int(np.ceil(M / ncols))

    # 如果需要保存，先确保目录存在
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    for p in range(pages):
        start = p * ncols
        end = min(M, start + ncols)
        cols = end - start

        fig, axes = plt.subplots(2, ncols, figsize=(4 * ncols, 6), sharex=True)
        if cols == 1:
            # axes 会是 1D 的，转换为 2D 方便统一处理
            axes = np.array([[axes[0]], [axes[1]]])
        fig.suptitle(title + (f" (page {p+1}/{pages})" if pages > 1 else ""), fontsize=14)

        for j in range(ncols):
            ax_top = axes[0, j]
            ax_bot = axes[1, j]
            idx = start + j
            if idx >= M:
                # 隐藏多余子图
                ax_top.set_visible(False)
                ax_bot.set_visible(False)
                continue

            y_act = A[:, idx] if (A is not None and idx < A.shape[1]) else np.zeros_like(times)
            y_des = D[:, idx] if (D is not None and idx < D.shape[1]) else None
            if E_saved is not None and idx < E_saved.shape[1]:
                y_err = E_saved[:, idx]
            elif y_des is not None:
                y_err = y_des - y_act
            else:
                y_err = np.zeros_like(times)

            ax_top.plot(times, y_act, label=f"actual {labels[idx]}", color='C0')
            if y_des is not None:
                ax_top.plot(times, y_des, '--', label=f"desired {labels[idx]}", color='C1')
            ax_top.set_ylabel(f"{labels[idx]} ({unit_label})")
            ax_top.grid(True)
            ax_top.legend(fontsize='small', loc='upper right')

            ax_bot.plot(times, y_err, label=f"{labels[idx]} error (desired - actual) ({unit_label})", color='C3')
            ax_bot.axhline(0, color='k', linewidth=0.5, alpha=0.5)
            ax_bot.set_ylabel("error")
            ax_bot.grid(True)
            ax_bot.legend(fontsize='small', loc='upper right')

        axes[-1, 0].set_xlabel("time (s)")
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        # 如果需要保存，先保存到文件
        if save_dir:
            # 简单清理标题作为文件名
            fname = title.replace(" ", "_").replace("/", "_")
            if pages > 1:
                fname = f"{fname}_page{p+1}.png"
            else:
                fname = f"{fname}.png"
            out_path = os.path.join(save_dir, fname)
            try:
                fig.savefig(out_path, dpi=200)
                print(f"saved: {out_path}")
            except Exception as e:
                print(f"failed to save {out_path}: {e}")

        # 始终尝试显示（如果在无头环境可能会报错）
        try:
            plt.show()
        except Exception as e:
            print(f"show failed (headless?): {e}")
        plt.close(fig)

def main():
    # 直接从文件顶部配置读取参数（不使用命令行）
    npz_file = npz_path
    if not os.path.isfile(npz_file):
        raise SystemExit(f"file not found: {npz_file}")
    data = np.load(npz_file, allow_pickle=True)

    # 根据配置决定保存目录
    save_dir = None
    if SAVE_FIGS:
        base = OUT_BASE_DIR if OUT_BASE_DIR is not None else os.path.dirname(os.path.abspath(npz_file))
        if USE_TIMESTAMP_DIR:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_dir = os.path.join(base, f"plots_{timestamp}")
        else:
            save_dir = os.path.join(base, "plots")
        os.makedirs(save_dir, exist_ok=True)

    # 时间轴
    times = safe_get(data, "times")
    if times is None:
        # 推断长度，假定 dt=0.005
        sample = None
        for k in data.files:
            if k.startswith("actual_"):
                sample = data[k]
                break
        if sample is None:
            raise SystemExit("npz 没有实际数据用于推断时间轴")
        length = np.asarray(sample).shape[0]
        times = np.arange(length) * 0.005
    times = np.asarray(times)

    # 读取数据
    actual_base = safe_get(data, "actual_base_positions")
    desired_base = safe_get(data, "desired_base_positions")
    base_error_saved = safe_get(data, "base_position_errors")

    actual_kinova = safe_get(data, "actual_kinova_positions")
    desired_kinova = safe_get(data, "desired_kinova_positions")
    kinova_error_saved = safe_get(data, "kinova_position_errors")

    actual_dynamic = safe_get(data, "actual_dynamic_obstacle1_positions")
    desired_dynamic = safe_get(data, "desired_dynamic_obstacle1_positions")
    dynamic_error_saved = safe_get(data, "dynamic_obstacle1_position_errors")

    actual_art = safe_get(data, "actual_articulate_positions")
    # 若有期望铰接数据，可扩展读取；当前脚本以实际为主
    desired_art = safe_get(data, "desired_articulate_positions") if "desired_articulate_positions" in data.files else None
    art_error_saved = None  # npz 中当前没有专门保存 articulate 的 error，若有可读取

    # 单位转换
    # base/dynamic: m -> cm
    if actual_base is not None:
        actual_base = np.asarray(actual_base) * 100.0
    if desired_base is not None:
        desired_base = np.asarray(desired_base) * 100.0
    if actual_dynamic is not None:
        actual_dynamic = np.asarray(actual_dynamic) * 100.0
    if desired_dynamic is not None:
        desired_dynamic = np.asarray(desired_dynamic) * 100.0
    if base_error_saved is not None:
        base_error_saved = np.asarray(base_error_saved)
    if dynamic_error_saved is not None:
        dynamic_error_saved = np.asarray(dynamic_error_saved) * 100.0

    # kinova / articulate: rad -> deg
    if actual_kinova is not None:
        actual_kinova = np.degrees(np.asarray(actual_kinova))
    if desired_kinova is not None:
        desired_kinova = np.degrees(np.asarray(desired_kinova))
    if kinova_error_saved is not None:
        kinova_error_saved = np.degrees(np.asarray(kinova_error_saved))
    if actual_art is not None:
        actual_art = np.degrees(np.asarray(actual_art)).reshape((-1,1)) if np.asarray(actual_art).ndim == 1 else np.degrees(np.asarray(actual_art))
    if desired_art is not None:
        desired_art = np.degrees(np.asarray(desired_art)).reshape((-1,1)) if np.asarray(desired_art).ndim == 1 else np.degrees(np.asarray(desired_art))

    # 绘图：base（三变量）
    labels_base = ["base_x", "base_y", "base_yaw"]
    # 对 yaw 如果原始是 rad，desired/actual 已转换为 cm 对 yaw 会不正确 — 脚本优先使用原始 actual_base_positions 的第三列（rad->deg）
    # 尝试从原 npz raw 值重取 yaw（未乘 100）
    raw_ab = safe_get(data, "actual_base_positions")
    raw_db = safe_get(data, "desired_base_positions")
    if raw_ab is not None:
        raw_ab = np.asarray(raw_ab)
        # 使用 raw_ab[:,0:2] *100, raw_ab[:,2] -> deg
        ab_plot = None
        db_plot = None
        try:
            ax = raw_ab.copy()
            ax[:,0:2] = ax[:,0:2] * 100.0
            ax[:,2] = np.degrees(ax[:,2])
            ab_plot = ax
            if raw_db is not None:
                dx = np.asarray(raw_db).copy()
                dx[:,0:2] = dx[:,0:2] * 100.0
                dx[:,2] = np.degrees(dx[:,2])
                db_plot = dx
        except Exception:
            ab_plot = actual_base
            db_plot = desired_base
    else:
        ab_plot = actual_base
        db_plot = desired_base

    # base 的误差单位： x,y(cm)，yaw(deg) 需要特殊处理：如果 base_error_saved exists assume it's [x,y,yaw(rad)] -> convert yaw to deg and x,y to cm
    if base_error_saved is not None:
        be = np.asarray(base_error_saved)
        if be.ndim == 2 and be.shape[1] >= 3:
            be[:,0:2] = be[:,0:2] * 100  # already cm
            be[:,2] = np.degrees(be[:,2])  # rad->deg
        base_err_plot = be
    else:
        # compute from desired - actual with unit-consistent arrays if possible
        if ab_plot is not None and db_plot is not None:
            base_err_plot = db_plot - ab_plot
        else:
            base_err_plot = None

    plot_group("Base — units: x,y (cm), yaw (deg)", times, ab_plot, db_plot, base_err_plot, labels_base, "cm / deg", save_dir=save_dir)

    # 绘图：Kinova 7 joints
    labels_kin = [f"joint_{i+1}" for i in range(7)]
    plot_group("Kinova joint positions (deg)", times, actual_kinova, desired_kinova, kinova_error_saved, labels_kin, "deg", save_dir=save_dir)

    # 绘图：动态障碍物
    labels_dyn = ["obs_x", "obs_y"]
    plot_group("Dynamic obstacle positions (cm)", times, actual_dynamic, desired_dynamic, dynamic_error_saved, labels_dyn, "cm", save_dir=save_dir)

    # 绘图：铰接体
    labels_art = ["articulate_joint"]
    plot_group("Articulate joint (deg)", times, actual_art, desired_art, art_error_saved, labels_art, "deg", save_dir=save_dir)

    print("绘图完成。")

if __name__ == "__main__":
    main()