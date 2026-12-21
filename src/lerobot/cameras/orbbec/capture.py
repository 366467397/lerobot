import sys
from pathlib import Path

# 当前文件在 .../lerobot/cameras/orbbec/ 目录下
PKG_ROOT = Path(__file__).resolve().parents[3]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

import cv2
from lerobot.cameras.orbbec import OrbbecCamera, OrbbecCameraConfig


def main():
    cameras = OrbbecCamera.find_cameras()
    if not cameras:
        print("未检测到 Orbbec 相机，请检查连接或权限。")
        return

    # fps、width、height 需同时设置，其余使用默认配置
    config = OrbbecCameraConfig(
        serial_number_or_name=cameras[0]["id"],
        width=640,
        height=480,
        fps=30,
    )
    camera = OrbbecCamera(config)

    try:
        camera.connect(warmup=True)
        image = camera.read()  # 默认返回 RGB 格式
        output_path = Path(__file__).resolve().parent / "capture.jpg"
        cv2.imwrite(str(output_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        print(f"已保存图片至: {output_path} ({image.shape[1]}x{image.shape[0]})")
    finally:
        camera.disconnect()


if __name__ == "__main__":
    main()
