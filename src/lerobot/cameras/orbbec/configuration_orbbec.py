# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass

from ..configs import CameraConfig, ColorMode, Cv2Rotation


@CameraConfig.register_subclass("orbbec")
@dataclass
class OrbbecCameraConfig(CameraConfig):
    """Configuration class for Orbbec depth cameras (e.g., Gemini 305, Gemini 355L).

    Example configurations:
    ```python
    # Basic RGB configuration by serial number
    OrbbecCameraConfig(serial_number_or_name="AY385410012", fps=30, width=640, height=480)

    # RGB + Depth (with optional hardware/software D2C alignment)
    OrbbecCameraConfig(
        serial_number_or_name="Orbbec Gemini 305",
        fps=30,
        width=640,
        height=480,
        use_depth=True,
        align_depth_to_color=True,
    )
    ```

    Attributes:
        fps: Requested frames per second for the stream.
        width: Requested frame width in pixels.
        height: Requested frame height in pixels.
        serial_number_or_name: Unique serial number or device name to identify the camera.
        color_mode: Color mode for image output (RGB or BGR). Defaults to RGB.
        use_rgb: Whether to enable the color stream. Defaults to True.
        use_depth: Whether to enable depth stream. Defaults to False.
        align_depth_to_color: Whether to align depth frames to the color sensor (D2C).
            Requires both `use_rgb=True` and `use_depth=True`. Defaults to False.
        enable_frame_sync: Whether to enable hardware/SDK frame synchronization between
            color and depth streams. Defaults to True.
        rotation: Image rotation setting (0°, 90°, 180°, or 270°). Defaults to no rotation.
        warmup_s: Time reading frames before returning from connect (in seconds).
        exposure: Manual exposure value for the color sensor. Defaults to None (auto-exposure).
        gain: Manual gain value for the color sensor. Defaults to None.
        white_balance: Manual white balance value for the color sensor. Defaults to None.
    """

    serial_number_or_name: str
    color_mode: ColorMode = ColorMode.RGB
    use_rgb: bool = True
    use_depth: bool = False
    align_depth_to_color: bool = False
    enable_frame_sync: bool = True
    rotation: Cv2Rotation = Cv2Rotation.NO_ROTATION
    warmup_s: int = 1
    exposure: int | None = 50
    gain: int | None = 30
    white_balance: int | None = None

    def __post_init__(self) -> None:
        self.color_mode = ColorMode(self.color_mode)
        self.rotation = Cv2Rotation(self.rotation)

        if not self.use_rgb and not self.use_depth:
            raise ValueError("At least one of `use_rgb` or `use_depth` must be enabled.")

        if self.align_depth_to_color and (not self.use_rgb or not self.use_depth):
            raise ValueError("`align_depth_to_color=True` requires both `use_rgb=True` and `use_depth=True`.")

        manual_color_options = {
            "exposure": self.exposure,
            "gain": self.gain,
            "white_balance": self.white_balance,
        }
        configured_color_options = [name for name, value in manual_color_options.items() if value is not None]
        if configured_color_options and not self.use_rgb:
            raise ValueError(
                "Manual color sensor options require `use_rgb=True`. "
                f"Configured options: {configured_color_options}."
            )

        values = (self.fps, self.width, self.height)
        if any(v is not None for v in values) and any(v is None for v in values):
            raise ValueError(
                "For `fps`, `width` and `height`, either all of them need to be set, or none of them."
            )
