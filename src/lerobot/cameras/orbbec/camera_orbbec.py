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

"""
Provides the OrbbecCamera class for capturing frames from Orbbec RGB-D cameras
(such as Gemini 305 and Gemini 355L) via `pyorbbecsdk` (Orbbec SDK v2).
"""

import logging
import time
from threading import Event, Lock, Thread
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from numpy.typing import NDArray

from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected
from lerobot.utils.errors import DeviceNotConnectedError
from lerobot.utils.import_utils import require_package

try:
    import pyorbbecsdk as ob
except ImportError:
    ob = None

from ..camera import Camera
from ..configs import ColorMode
from ..utils import get_cv2_rotation
from .configuration_orbbec import OrbbecCameraConfig

logger = logging.getLogger(__name__)


def _decode_color_frame(color_frame: "ob.VideoFrame") -> NDArray[np.uint8]:
    """Convert an Orbbec VideoFrame into an HxWx3 RGB uint8 numpy array."""
    width = color_frame.get_width()
    height = color_frame.get_height()
    fmt = color_frame.get_format()
    raw_data = np.frombuffer(color_frame.get_data(), dtype=np.uint8)

    if fmt == ob.OBFormat.RGB:
        return raw_data.reshape((height, width, 3))
    if fmt == ob.OBFormat.BGR:
        bgr = raw_data.reshape((height, width, 3))
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if fmt == ob.OBFormat.MJPG:
        bgr = cv2.imdecode(raw_data, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError("Failed to decode MJPG color frame from Orbbec camera.")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if fmt == ob.OBFormat.YUYV:
        yuyv = raw_data.reshape((height, width, 2))
        return cv2.cvtColor(yuyv, cv2.COLOR_YUV2RGB_YUYV)
    if fmt == ob.OBFormat.UYVY:
        uyvy = raw_data.reshape((height, width, 2))
        return cv2.cvtColor(uyvy, cv2.COLOR_YUV2RGB_UYVY)

    # Fallback via SDK FormatConvertFilter if available
    if hasattr(ob, "FormatConvertFilter") and hasattr(ob, "OBConvertFormat"):
        convert_filter = ob.FormatConvertFilter()
        target_fmt_map = {
            ob.OBFormat.I420: ob.OBConvertFormat.I420_TO_RGB888,
            ob.OBFormat.NV12: ob.OBConvertFormat.NV12_TO_RGB888,
            ob.OBFormat.NV21: ob.OBConvertFormat.NV21_TO_RGB888,
            ob.OBFormat.RGBA: ob.OBConvertFormat.RGBA_TO_RGB888,
            ob.OBFormat.BGRA: ob.OBConvertFormat.BGRA_TO_RGB888,
        }
        if fmt in target_fmt_map:
            convert_filter.set_format_convert_type(target_fmt_map[fmt])
            converted = convert_filter.process(color_frame)
            if converted is not None:
                vframe = converted.as_video_frame()
                return np.frombuffer(vframe.get_data(), dtype=np.uint8).reshape((height, width, 3))

    raise RuntimeError(f"Unsupported Orbbec color frame format: {fmt}")


class OrbbecCamera(Camera):
    """
    Manages interactions with Orbbec depth cameras (e.g., Gemini 305, Gemini 355L)
    using `pyorbbecsdk` (Orbbec SDK v2).

    Identifies devices reliably via serial number (recommended when connecting multiple
    cameras such as Gemini 305 + Gemini 355L simultaneously) or unique device name.

    Example:
    ```python
    from lerobot.cameras.orbbec import OrbbecCamera, OrbbecCameraConfig

    config = OrbbecCameraConfig(
        serial_number_or_name="AY385410012",
        fps=30,
        width=640,
        height=480,
        use_depth=True,
        align_depth_to_color=True,
    )
    camera = OrbbecCamera(config)
    camera.connect()
    color_image = camera.read()
    depth_map = camera.read_depth()
    camera.disconnect()
    ```
    """

    _MAX_CONNECT_ATTEMPTS = 3

    def __init__(self, config: OrbbecCameraConfig):
        if ob is None:
            require_package("pyorbbecsdk2", extra="orbbec", import_name="pyorbbecsdk")
        super().__init__(config)

        self.config = config
        self.width: int | None = config.width
        self.height: int | None = config.height

        self.serial_number = self._resolve_serial_number(config.serial_number_or_name)

        self.fps = config.fps
        self.color_mode = config.color_mode
        self.use_rgb = config.use_rgb
        self.use_depth = config.use_depth
        self.align_depth_to_color = config.align_depth_to_color
        self.enable_frame_sync = config.enable_frame_sync
        self.warmup_s = config.warmup_s
        self.exposure: int | None = config.exposure
        self.gain: int | None = config.gain
        self.white_balance: int | None = config.white_balance

        self.ob_context: ob.Context | None = None
        self.ob_device: ob.Device | None = None
        self.ob_pipeline: ob.Pipeline | None = None
        self.ob_config: ob.Config | None = None
        self.align_filter: Any | None = None

        self.thread: Thread | None = None
        self.stop_event: Event | None = None
        self.frame_lock: Lock = Lock()
        self.latest_color_frame: NDArray[Any] | None = None
        self.latest_depth_frame: NDArray[Any] | None = None
        self.latest_timestamp: float | None = None
        self.new_frame_event: Event = Event()

        self.rotation: int | None = get_cv2_rotation(config.rotation)
        self.capture_width: int | None = None
        self.capture_height: int | None = None
        self._reset_connection_settings()

    def __str__(self) -> str:
        return f"{self.__class__.__name__}({self.serial_number})"

    def _reset_connection_settings(self) -> None:
        self.fps = self.config.fps
        self.width = self.config.width
        self.height = self.config.height
        self.warmup_s = self.config.warmup_s
        self.capture_width, self.capture_height = self.width, self.height
        if self.rotation in [cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE]:
            self.capture_width, self.capture_height = self.height, self.width

    @property
    def is_connected(self) -> bool:
        return self.ob_pipeline is not None and self.ob_device is not None

    @staticmethod
    def find_cameras() -> list[dict[str, Any]]:
        """Detects available Orbbec cameras connected to the system."""
        if ob is None:
            require_package("pyorbbecsdk2", extra="orbbec", import_name="pyorbbecsdk")
        found_cameras_info: list[dict[str, Any]] = []
        ctx = ob.Context()
        device_list = ctx.query_devices()
        count = device_list.get_count()

        for i in range(count):
            device = device_list.get_device_by_index(i)
            info = device.get_device_info()
            camera_info: dict[str, Any] = {
                "name": info.get_name(),
                "type": "Orbbec",
                "id": info.get_serial_number(),
                "firmware_version": info.get_firmware_version(),
                "pid": hex(info.get_pid()),
                "vid": hex(info.get_vid()),
                "connection_type": info.get_connection_type(),
            }

            try:
                sensor_list = device.get_sensor_list()
                for s_idx in range(sensor_list.get_count()):
                    sensor = sensor_list.get_sensor_by_index(s_idx)
                    if sensor.get_type() == ob.OBSensorType.COLOR_SENSOR:
                        profiles = sensor.get_stream_profile_list()
                        default_profile = profiles.get_default_video_stream_profile()
                        if default_profile is not None:
                            camera_info["default_stream_profile"] = {
                                "stream_type": "Color",
                                "format": str(default_profile.get_format()),
                                "width": default_profile.get_width(),
                                "height": default_profile.get_height(),
                                "fps": default_profile.get_fps(),
                            }
                        break
            except Exception as e:
                logger.debug(f"Could not query default stream profile for {camera_info['id']}: {e}")

            found_cameras_info.append(camera_info)

        return found_cameras_info

    def _resolve_serial_number(self, serial_number_or_name: str) -> str:
        camera_infos = self.find_cameras()
        # Exact match on serial number first
        for cam in camera_infos:
            if str(cam["id"]) == serial_number_or_name:
                return str(cam["id"])

        # Match by device name (e.g., "Orbbec Gemini 305" or "Orbbec Gemini 355L")
        matched = [cam for cam in camera_infos if serial_number_or_name in str(cam["name"])]
        if not matched:
            available = [(cam["name"], cam["id"]) for cam in camera_infos]
            raise ValueError(
                f"No Orbbec camera found matching '{serial_number_or_name}'. Available devices: {available}"
            )
        if len(matched) > 1:
            sns = [cam["id"] for cam in matched]
            raise ValueError(
                f"Multiple Orbbec cameras match '{serial_number_or_name}'. "
                f"Please specify the exact serial number instead. Found SNs: {sns}"
            )
        return str(matched[0]["id"])

    def _hardware_reset(self, wait_s: float = 5.0) -> None:
        """Reboot the Orbbec device to recover an unresponsive stream."""
        try:
            ctx = ob.Context()
            device_list = ctx.query_devices()
            device = device_list.get_device_by_serial_number(self.serial_number)
            if device is not None:
                logger.info(f"{self} rebooting device for recovery.")
                device.reboot()
                time.sleep(wait_s)
        except Exception as e:
            logger.warning(f"{self} reboot failed or skipped: {e}")

    def _select_video_profile(
        self,
        pipeline: "ob.Pipeline",
        sensor_type: "ob.OBSensorType",
        preferred_formats: list["ob.OBFormat"],
    ) -> "ob.VideoStreamProfile":
        profile_list = pipeline.get_stream_profile_list(sensor_type)
        if profile_list is None:
            raise RuntimeError(f"{self}: sensor {sensor_type} is not available on this device.")

        if self.capture_width and self.capture_height and self.fps:
            for fmt in preferred_formats:
                try:
                    return profile_list.get_video_stream_profile(
                        self.capture_width, self.capture_height, fmt, self.fps
                    )
                except Exception:
                    continue
            raise ValueError(
                f"{self}: no stream profile matching {self.capture_width}x{self.capture_height}@{self.fps}fps "
                f"for {sensor_type} with formats {preferred_formats}."
            )

        return profile_list.get_default_video_stream_profile()

    def _configure_pipeline(self, pipeline: "ob.Pipeline", ob_config: "ob.Config") -> None:
        if self.use_rgb:
            color_profile = self._select_video_profile(
                pipeline,
                ob.OBSensorType.COLOR_SENSOR,
                [ob.OBFormat.RGB, ob.OBFormat.MJPG, ob.OBFormat.YUYV, ob.OBFormat.BGR],
            )
            ob_config.enable_stream(color_profile)
            if self.fps is None:
                self.fps = color_profile.get_fps()
            if self.width is None or self.height is None:
                actual_w, actual_h = int(color_profile.get_width()), int(color_profile.get_height())
                if self.rotation in [cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE]:
                    self.width, self.height = actual_h, actual_w
                else:
                    self.width, self.height = actual_w, actual_h
                self.capture_width, self.capture_height = actual_w, actual_h

        if self.use_depth:
            depth_profile = self._select_video_profile(
                pipeline,
                ob.OBSensorType.DEPTH_SENSOR,
                [ob.OBFormat.Y16],
            )
            ob_config.enable_stream(depth_profile)
            if not self.use_rgb:
                if self.fps is None:
                    self.fps = depth_profile.get_fps()
                if self.width is None or self.height is None:
                    actual_w, actual_h = int(depth_profile.get_width()), int(depth_profile.get_height())
                    if self.rotation in [cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE]:
                        self.width, self.height = actual_h, actual_w
                    else:
                        self.width, self.height = actual_w, actual_h
                    self.capture_width, self.capture_height = actual_w, actual_h

        if self.align_depth_to_color:
            # Prefer hardware D2C alignment when supported (Gemini 305 / 355L support HW D2C),
            # falling back to AlignFilter(OBStreamType.COLOR_STREAM) if needed.
            if hasattr(ob_config, "set_align_mode") and hasattr(ob, "OBAlignMode"):
                try:
                    ob_config.set_align_mode(ob.OBAlignMode.HW_MODE)
                except Exception:
                    ob_config.set_align_mode(ob.OBAlignMode.SW_MODE)
            elif hasattr(ob, "AlignFilter") and hasattr(ob, "OBStreamType"):
                self.align_filter = ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)

        if self.enable_frame_sync and self.use_rgb and self.use_depth:
            try:
                pipeline.enable_frame_sync()
            except Exception as e:
                logger.warning(f"{self}: enable_frame_sync() failed, continuing without sync: {e}")

    def _configure_sensor_options(self, device: "ob.Device") -> None:
        if self.exposure is None and self.gain is None and self.white_balance is None:
            return

        if self.exposure is not None or self.gain is not None:
            if device.is_property_supported(
                ob.OBPropertyID.OB_PROP_COLOR_AUTO_EXPOSURE_BOOL, ob.OBPermissionType.PERMISSION_WRITE
            ):
                device.set_bool_property(ob.OBPropertyID.OB_PROP_COLOR_AUTO_EXPOSURE_BOOL, False)

        if self.exposure is not None:
            device.set_int_property(ob.OBPropertyID.OB_PROP_COLOR_EXPOSURE_INT, int(self.exposure))

        if self.gain is not None:
            device.set_int_property(ob.OBPropertyID.OB_PROP_COLOR_GAIN_INT, int(self.gain))

        if self.white_balance is not None:
            if device.is_property_supported(
                ob.OBPropertyID.OB_PROP_COLOR_AUTO_WHITE_BALANCE_BOOL, ob.OBPermissionType.PERMISSION_WRITE
            ):
                device.set_bool_property(ob.OBPropertyID.OB_PROP_COLOR_AUTO_WHITE_BALANCE_BOOL, False)
            device.set_int_property(ob.OBPropertyID.OB_PROP_COLOR_WHITE_BALANCE_INT, int(self.white_balance))

    def _open_pipeline(self) -> None:
        ctx = ob.Context()
        device_list = ctx.query_devices()
        device = device_list.get_device_by_serial_number(self.serial_number)
        if device is None:
            raise ConnectionError(
                f"Failed to find Orbbec device with serial number '{self.serial_number}'. "
                "Run `lerobot-find-cameras` to check connected cameras."
            )

        pipeline = ob.Pipeline(device)
        ob_config = ob.Config()
        self.align_filter = None

        try:
            self._configure_pipeline(pipeline, ob_config)
            self._configure_sensor_options(device)
            pipeline.start(ob_config)
        except Exception as e:
            raise ConnectionError(f"Failed to start Orbbec pipeline for {self}: {e}") from e

        self.ob_context = ctx
        self.ob_device = device
        self.ob_pipeline = pipeline
        self.ob_config = ob_config

        try:
            self._start_read_thread()
        except BaseException:
            self._release_after_failed_setup()
            raise

    def _run_warmup(self) -> None:
        self.warmup_s = max(self.warmup_s, 1)
        warmup_read = self.async_read if self.use_rgb else self.async_read_depth
        start_time = time.time()
        while time.time() - start_time < self.warmup_s:
            warmup_read(timeout_ms=self.warmup_s * 1000)
            time.sleep(0.1)
        with self.frame_lock:
            if (self.use_rgb and self.latest_color_frame is None) or (
                self.use_depth and self.latest_depth_frame is None
            ):
                raise ConnectionError(f"{self} failed to capture frames during warmup.")

    def _release_after_failed_setup(self) -> None:
        try:
            self._cleanup_resources()
        except Exception:
            logger.exception(f"Failed to fully clean up {self} after connect() failed.")
        self._reset_connection_settings()

    @check_if_already_connected
    def connect(self, warmup: bool = True) -> None:
        if not warmup:
            self._open_pipeline()
            logger.info(f"{self} connected.")
            return

        last_error: Exception | None = None
        for attempt in range(1, self._MAX_CONNECT_ATTEMPTS + 1):
            if attempt == self._MAX_CONNECT_ATTEMPTS:
                self._hardware_reset()

            self._open_pipeline()
            connected = False
            try:
                self._run_warmup()
                connected = True
            except (TimeoutError, ConnectionError) as e:
                last_error = e
            finally:
                if not connected:
                    self._release_after_failed_setup()

            if connected:
                logger.info(f"{self} connected.")
                return

            logger.warning(f"{self} warmup failed (attempt {attempt}/{self._MAX_CONNECT_ATTEMPTS}).")

        raise ConnectionError(
            f"{self} failed to capture frames after {self._MAX_CONNECT_ATTEMPTS} attempts."
        ) from last_error

    def _postprocess_image(self, image: NDArray[Any], depth_frame: bool = False) -> NDArray[Any]:
        if self.color_mode not in (ColorMode.RGB, ColorMode.BGR):
            raise ValueError(
                f"Invalid requested color mode '{self.color_mode}'. Expected {ColorMode.RGB} or {ColorMode.BGR}."
            )

        if depth_frame:
            h, w = image.shape
        else:
            h, w, c = image.shape
            if c != 3:
                raise RuntimeError(f"{self} frame channels={c} do not match expected 3 channels (RGB/BGR).")

        if h != self.capture_height or w != self.capture_width:
            raise RuntimeError(
                f"{self} frame width={w} or height={h} do not match configured "
                f"width={self.capture_width} or height={self.capture_height}."
            )

        processed_image = image
        if not depth_frame and self.color_mode == ColorMode.BGR:
            processed_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        if self.rotation in [cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180]:
            processed_image = cv2.rotate(processed_image, self.rotation)

        return processed_image

    def _read_from_hardware(self) -> "ob.FrameSet":
        if self.ob_pipeline is None:
            raise RuntimeError(f"{self}: ob_pipeline must be initialized before use.")

        frameset = self.ob_pipeline.wait_for_frames(1000)
        if frameset is None:
            raise TimeoutError(f"{self} timed out waiting for frameset from Orbbec pipeline.")

        if self.align_filter is not None:
            aligned = self.align_filter.process(frameset)
            if aligned is not None:
                frameset = aligned.as_frame_set()

        return frameset

    def _read_loop(self) -> None:
        stop_event = self.stop_event
        if stop_event is None:
            raise RuntimeError(f"{self}: stop_event is not initialized before starting read loop.")

        failure_count = 0
        while not stop_event.is_set():
            try:
                frameset = self._read_from_hardware()

                processed_color_frame = None
                processed_depth_frame = None

                if self.use_rgb:
                    color_frame_raw = frameset.get_color_frame()
                    if color_frame_raw is None:
                        continue
                    rgb_image = _decode_color_frame(color_frame_raw)
                    processed_color_frame = self._postprocess_image(rgb_image, depth_frame=False)

                if self.use_depth:
                    depth_frame_raw = frameset.get_depth_frame()
                    if depth_frame_raw is None:
                        continue
                    d_w = depth_frame_raw.get_width()
                    d_h = depth_frame_raw.get_height()
                    scale = depth_frame_raw.get_depth_scale()
                    depth_raw = np.frombuffer(depth_frame_raw.get_data(), dtype=np.uint16).reshape((d_h, d_w))
                    # Convert raw depth units to millimeters (uint16) to match LeRobot DepthCamera contract
                    if not np.isclose(scale, 1.0):
                        depth_mm = np.clip(np.rint(depth_raw.astype(np.float32) * scale), 0, 65535).astype(
                            np.uint16
                        )
                    else:
                        depth_mm = depth_raw.copy()
                    processed_depth_frame = self._postprocess_image(depth_mm, depth_frame=True)
                    if processed_depth_frame.ndim == 2:
                        processed_depth_frame = processed_depth_frame[..., np.newaxis]

                capture_time = time.perf_counter()

                with self.frame_lock:
                    if stop_event.is_set():
                        break
                    if self.use_rgb and processed_color_frame is not None:
                        self.latest_color_frame = processed_color_frame
                    if self.use_depth and processed_depth_frame is not None:
                        self.latest_depth_frame = processed_depth_frame
                    self.latest_timestamp = capture_time
                    self.new_frame_event.set()

                failure_count = 0

            except DeviceNotConnectedError:
                break
            except Exception as e:
                if failure_count <= 10:
                    failure_count += 1
                    logger.warning(f"Error reading frame in background thread for {self}: {e}")
                else:
                    raise RuntimeError(f"{self} exceeded maximum consecutive read failures.") from e

    def _start_read_thread(self) -> None:
        self._stop_read_thread()
        self.stop_event = Event()
        self.thread = Thread(target=self._read_loop, args=(), name=f"{self}_read_loop", daemon=True)
        self.thread.start()

    def _stop_read_thread(self) -> None:
        if self.stop_event is not None:
            self.stop_event.set()

        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=2.0)
            if self.thread.is_alive():
                logger.warning(f"{self} read thread did not terminate within timeout.")

        self.thread = None
        self.stop_event = None

        with self.frame_lock:
            self.latest_color_frame = None
            self.latest_depth_frame = None
            self.latest_timestamp = None
            self.new_frame_event.clear()

    def _cleanup_resources(self) -> None:
        read_thread = self.thread
        ob_pipeline = self.ob_pipeline

        try:
            self._stop_read_thread()
        finally:
            self.ob_pipeline = None
            self.ob_config = None
            self.ob_device = None
            self.ob_context = None
            self.align_filter = None
            try:
                if ob_pipeline is not None:
                    ob_pipeline.stop()
            finally:
                if read_thread is not None and read_thread.is_alive():
                    read_thread.join(timeout=2.0)

    def _read(self, read_depth: bool = False) -> NDArray[Any]:
        if self.thread is None or not self.thread.is_alive():
            raise RuntimeError(f"{self} read thread is not running.")
        self.new_frame_event.clear()
        return self._async_read(timeout_ms=10000, read_depth=read_depth)

    def _async_read(self, timeout_ms: float, read_depth: bool = False) -> NDArray[Any]:
        if self.thread is None or not self.thread.is_alive():
            raise RuntimeError(f"{self} read thread is not running.")

        if not self.new_frame_event.wait(timeout=timeout_ms / 1000.0):
            raise TimeoutError(
                f"Timed out waiting for frame from camera {self} after {timeout_ms} ms. "
                f"Read thread alive: {self.thread.is_alive()}."
            )

        with self.frame_lock:
            frame = self.latest_depth_frame if read_depth else self.latest_color_frame
            self.new_frame_event.clear()

        if frame is None:
            raise RuntimeError(f"Internal error: Event set but no frame available for {self}.")

        return frame

    def _read_latest(self, max_age_ms: int, read_depth: bool = False) -> NDArray[Any]:
        if self.thread is None or not self.thread.is_alive():
            raise RuntimeError(f"{self} read thread is not running.")

        with self.frame_lock:
            frame = self.latest_depth_frame if read_depth else self.latest_color_frame
            timestamp = self.latest_timestamp

        if frame is None or timestamp is None:
            raise RuntimeError(f"{self} has not captured any frames yet.")

        age_ms = (time.perf_counter() - timestamp) * 1e3
        if age_ms > max_age_ms:
            raise TimeoutError(
                f"{self} latest frame is too old: {age_ms:.1f} ms (max allowed: {max_age_ms} ms)."
            )

        return frame

    @check_if_not_connected
    def read(self, color_mode: ColorMode | None = None, timeout_ms: int = 0) -> NDArray[Any]:
        if color_mode is not None:
            logger.warning(f"{self} read() color_mode parameter is deprecated.")
        if timeout_ms:
            logger.warning(f"{self} read() timeout_ms parameter is deprecated.")
        if not self.use_rgb:
            raise RuntimeError(f"{self}: cannot read color — camera was configured with use_rgb=False.")
        return self._read(read_depth=False)

    @check_if_not_connected
    def async_read(self, timeout_ms: float = 200) -> NDArray[Any]:
        if not self.use_rgb:
            raise RuntimeError(f"{self}: cannot read color — camera was configured with use_rgb=False.")
        return self._async_read(timeout_ms=timeout_ms, read_depth=False)

    @check_if_not_connected
    def read_latest(self, max_age_ms: int = 500) -> NDArray[Any]:
        if not self.use_rgb:
            raise RuntimeError(f"{self}: cannot read color — camera was configured with use_rgb=False.")
        return self._read_latest(max_age_ms=max_age_ms, read_depth=False)

    @check_if_not_connected
    def read_depth(self, timeout_ms: int = 200) -> NDArray[np.uint16]:
        if timeout_ms:
            logger.warning(f"{self} read_depth() timeout_ms parameter is deprecated.")
        if not self.use_depth:
            raise RuntimeError(f"{self}: cannot read depth — depth stream is not enabled.")
        return self._read(read_depth=True)

    @check_if_not_connected
    def async_read_depth(self, timeout_ms: float = 200) -> NDArray[np.uint16]:
        if not self.use_depth:
            raise RuntimeError(f"{self}: cannot read depth — depth stream is not enabled.")
        return self._async_read(timeout_ms=timeout_ms, read_depth=True)

    @check_if_not_connected
    def read_latest_depth(self, max_age_ms: int = 500) -> NDArray[np.uint16]:
        if not self.use_depth:
            raise RuntimeError(f"{self}: cannot read depth — depth stream is not enabled.")
        return self._read_latest(max_age_ms=max_age_ms, read_depth=True)

    def disconnect(self) -> None:
        if not self.is_connected and self.thread is None:
            raise DeviceNotConnectedError(
                f"Attempted to disconnect {self}, but it appears already disconnected."
            )
        self._cleanup_resources()
        logger.info(f"{self} disconnected.")
