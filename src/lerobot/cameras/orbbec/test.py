import sys
from pathlib import Path

# 当前文件在 .../lerobot/cameras/orbbec/test_orbbec_camera.py
# parents[0]=orbbec, [1]=cameras, [2]=lerobot, [3]=lerobot的父目录 (src 或 项目根目录)
PKG_ROOT = Path(__file__).resolve().parents[3]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

import argparse
import time
from dataclasses import fields

import cv2
import numpy as np

try:
    import pyorbbecsdk as ob
except ImportError:
    ob = None

from lerobot.cameras.configs import ColorMode
from lerobot.cameras.orbbec import OrbbecCamera, OrbbecCameraConfig


def get_camera_ae_wb_status(device) -> tuple[int | None, bool | None, int | None, int | None]:
    """实时读取相机当前的色温(WB)、自动白平衡状态、曝光时间和增益。"""
    if device is None or ob is None:
        return None, None, None, None

    wb_val, auto_wb, exp_val, gain_val = None, None, None, None
    try:
        if device.is_property_supported(
            ob.OBPropertyID.OB_PROP_COLOR_WHITE_BALANCE_INT, ob.OBPermissionType.PERMISSION_READ
        ):
            wb_val = device.get_int_property(ob.OBPropertyID.OB_PROP_COLOR_WHITE_BALANCE_INT)

        if device.is_property_supported(
            ob.OBPropertyID.OB_PROP_COLOR_AUTO_WHITE_BALANCE_BOOL, ob.OBPermissionType.PERMISSION_READ
        ):
            auto_wb = device.get_bool_property(ob.OBPropertyID.OB_PROP_COLOR_AUTO_WHITE_BALANCE_BOOL)

        if device.is_property_supported(
            ob.OBPropertyID.OB_PROP_COLOR_EXPOSURE_INT, ob.OBPermissionType.PERMISSION_READ
        ):
            exp_val = device.get_int_property(ob.OBPropertyID.OB_PROP_COLOR_EXPOSURE_INT)

        if device.is_property_supported(
            ob.OBPropertyID.OB_PROP_COLOR_GAIN_INT, ob.OBPermissionType.PERMISSION_READ
        ):
            gain_val = device.get_int_property(ob.OBPropertyID.OB_PROP_COLOR_GAIN_INT)
    except Exception:
        pass

    return wb_val, auto_wb, exp_val, gain_val


def main():
    parser = argparse.ArgumentParser(description="Test OrbbecCamera connection and frame display.")
    parser.add_argument(
        "--sn",
        type=str,
        default=None,
        help="Camera serial number or device name (e.g., 'Gemini 305'). Defaults to the first detected camera.",
    )
    parser.add_argument("--width", type=int, default=640, help="Frame width")
    parser.add_argument("--height", type=int, default=480, help="Frame height")
    parser.add_argument("--fps", type=int, default=30, help="Target FPS")
    parser.add_argument("--no-depth", action="store_true", help="Disable depth stream")
    parser.add_argument("--max-depth-mm", type=int, default=2000, help="Max depth (mm) for visualization colormap")
    parser.add_argument("--wb", type=int, default=None, help="Manual white balance (e.g., 4600). None = Auto")
    parser.add_argument("--exposure", type=int, default=None, help="Manual exposure. None = Auto")
    parser.add_argument("--gain", type=int, default=None, help="Manual gain. None = Auto")
    args = parser.parse_args()

    # 1. 查找已连接的设备
    print("正在搜索 Orbbec 相机...")
    cameras = OrbbecCamera.find_cameras()
    if not cameras:
        print("未检测到任何 Orbbec 相机，请检查 USB 连接或 udev 权限。")
        return

    for idx, cam in enumerate(cameras):
        print(
            f"[{idx}] 型号: {cam['name']} | SN: {cam['id']} | "
            f"固件: {cam['firmware_version']} | 接口: {cam['connection_type']}"
        )

    target_sn = args.sn if args.sn is not None else cameras[0]["id"]
    use_depth = not args.no_depth

    # 2. 安全构建 OrbbecCameraConfig（检查字段是否存在，避免 dataclass 参数不匹配报错）
    valid_field_names = {f.name for f in fields(OrbbecCameraConfig)}
    config_kwargs = {
        "serial_number_or_name": target_sn,
        "fps": args.fps,
        "width": args.width,
        "height": args.height,
        "color_mode": ColorMode.BGR,
        "use_rgb": True,
        "use_depth": use_depth,
        "align_depth_to_color": use_depth,
    }
    optional_kwargs = {
        "white_balance": args.wb,
        "exposure": args.exposure,
        "gain": args.gain,
    }
    for k, v in optional_kwargs.items():
        if k in valid_field_names:
            config_kwargs[k] = v
        elif v is not None:
            print(f"警告: OrbbecCameraConfig 尚未定义字段 '{k}'，已忽略该参数。")

    config = OrbbecCameraConfig(**config_kwargs)

    camera = OrbbecCamera(config)
    print(f"\n正在连接相机 ({target_sn})...")
    camera.connect(warmup=True)
    print(f"连接成功！分辨率: {camera.width}x{camera.height} @ {camera.fps}fps")
    print("提示: 将白纸放在画面中央，待上方 WB 数值稳定后即可记录该色温值。")
    print("按 'q' 或 'ESC' 键退出测试。\n")

    frame_count = 0
    start_time = time.perf_counter()
    last_status_time = 0.0
    wb_val, auto_wb, exp_val, gain_val = None, None, None, None

    try:
        while True:
            color_frame = camera.read()
            depth_frame = camera.read_latest_depth(max_age_ms=500) if use_depth else None

            now = time.perf_counter()
            frame_count += 1
            elapsed = now - start_time
            actual_fps = frame_count / elapsed if elapsed > 0 else 0.0

            # 每 0.2 秒查询一次硬件寄存器，避免每帧频繁读取 USB 控制端点拖慢帧率
            if now - last_status_time >= 0.2:
                wb_val, auto_wb, exp_val, gain_val = get_camera_ae_wb_status(camera.ob_device)
                last_status_time = now

            display_color = color_frame.copy()

            # 第 1 行：设备序列号与实时帧率
            cv2.putText(
                display_color,
                f"SN: {camera.serial_number} | FPS: {actual_fps:.1f}",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
            )

            # 第 2 行：实时白平衡色温值与状态
            wb_mode_str = "Auto" if auto_wb else ("Manual" if auto_wb is False else "N/A")
            wb_text = f"WB: {wb_val}K ({wb_mode_str})" if wb_val is not None else "WB: Unsupported"
            cv2.putText(
                display_color,
                wb_text,
                (10, 56),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
            )

            # 第 3 行：实时曝光与增益状态
            exp_text = f"Exp: {exp_val} | Gain: {gain_val}"
            cv2.putText(
                display_color,
                exp_text,
                (10, 84),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 200, 0),
                2,
            )

            if depth_frame is not None:
                depth_2d = np.squeeze(depth_frame)
                depth_clipped = np.clip(depth_2d, 0, args.max_depth_mm)
                depth_norm = (depth_clipped.astype(np.float32) / args.max_depth_mm * 255).astype(np.uint8)
                depth_colormap = cv2.applyColorMap(depth_norm, cv2.COLORMAP_JET)
                depth_colormap[depth_2d == 0] = 0

                cy, cx = depth_2d.shape[0] // 2, depth_2d.shape[1] // 2
                center_dist = depth_2d[cy, cx]
                cv2.circle(depth_colormap, (cx, cy), 4, (255, 255, 255), -1)
                cv2.putText(
                    depth_colormap,
                    f"Center: {center_dist} mm",
                    (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                )

                combined = np.hstack((display_color, depth_colormap))
                cv2.imshow("Orbbec RGB + Depth", combined)
            else:
                cv2.imshow("Orbbec RGB", display_color)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

    except KeyboardInterrupt:
        print("\n用户中断测试。")
    finally:
        if wb_val is not None:
            print(f"\n退出前实时参数快照 -> white_balance={wb_val}, exposure={exp_val}, gain={gain_val}")
        print("正在断开相机连接...")
        camera.disconnect()
        cv2.destroyAllWindows()
        print("测试结束。")


if __name__ == "__main__":
    main()