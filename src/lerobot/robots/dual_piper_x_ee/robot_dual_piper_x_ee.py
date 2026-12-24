from dataclasses import dataclass, field  # 导入dataclass用于定义LeRobot配置类
import json  # 用于JSON编解码
import threading  # 用于后台线程异步接收ZMQ状态
import time  # 用于复位等待
import numpy as np
import zmq  # 导入ZeroMQ

from lerobot.cameras import CameraConfig, make_cameras_from_configs  # 导入LeRobot相机配置与工厂函数
from lerobot.robots.config import RobotConfig  # 导入LeRobot机器人配置基类
from lerobot.robots.robot import Robot  # 导入LeRobot机器人抽象基类
from scipy.spatial.transform import Rotation as R

STATE_KEYS = [  # 定义14维观测状态的键名（与数据集特征对齐）
    "left_ee_x.pos", "left_ee_y.pos", "left_ee_z.pos", "left_ee_rx.pos", "left_ee_ry.pos", "left_ee_rz.pos", "left_gripper.pos",  # 左臂末端位姿+夹爪
    "right_ee_x.pos", "right_ee_y.pos", "right_ee_z.pos", "right_ee_rx.pos", "right_ee_ry.pos", "right_ee_rz.pos", "right_gripper.pos",  # 右臂末端位姿+夹爪
]
ACTION_KEYS = [  # 定义14维动作空间的键名（相对增量+夹爪）
    "left_ee_dx.pos", "left_ee_dy.pos", "left_ee_dz.pos", "left_ee_drx.pos", "left_ee_dry.pos", "left_ee_drz.pos", "left_gripper.pos",  # 左臂末端增量+夹爪
    "right_ee_dx.pos", "right_ee_dy.pos", "right_ee_dz.pos", "right_ee_drx.pos", "right_ee_dry.pos", "right_ee_drz.pos", "right_gripper.pos",  # 右臂末端增量+夹爪
]


@RobotConfig.register_subclass("dual_piper_x_ee")  # 向LeRobot注册配置类型名，供CLI/配置文件识别
@dataclass  # 声明为数据类
class DualPiperXEEConfig(RobotConfig):  # 定义双臂Piper X末端控制配置类
    zmq_state_addr: str = "tcp://127.0.0.1:5555"  # 订阅桥接节点状态的ZMQ地址
    zmq_cmd_addr: str = "tcp://127.0.0.1:5556"  # 发送动作指令给桥接节点的ZMQ地址
    max_delta_pos: float = 0.02  # LeRobot侧二次安全限幅：单步最大平移2cm
    max_delta_rot: float = 0.10  # LeRobot侧二次安全限幅：单步最大旋转0.1rad
    cameras: dict[str, CameraConfig] = field(default_factory=dict)  # 挂载的本地USB/RGB-D相机配置字典
    execute_actions: bool = False #默认False：遥操与录制时只读不执行；推理时设为True
    depth_min_mm: float = 500.0   # 相机到机械臂最高运动/盒子顶面的最小距离
    depth_max_mm: float = 1200.0   # 相机到桌面底板的距离
    # 自定义复位目标位姿：14维 [左臂6D位姿+左夹爪, 右臂6D位姿+右夹爪]
    # 若为 None，则 reset_to_home() 不执行移动（或按你的需求设为具体坐标）
    home_ee_pose: list[float] | None = field(default_factory=lambda:[0.24877925759081693, 0.007630995864518799, 0.21976718474453694, -1.8678599889175758, 1.8148900725291641, -0.6281324416197843, 0, 0.27406045324584466, -0.01775218641424011, 0.19125266064486146, -1.8353698827997877, 1.9620173306970998, -0.5182966207244433, 0])
    reset_duration_s: float = 2.0


class DualPiperXEE(Robot):  # 实现LeRobot标准Robot子类
    config_class = DualPiperXEEConfig  # 绑定对应的配置类
    name = "dual_piper_x_ee"  # 机器人类型名称

    def __init__(self, config: DualPiperXEEConfig):  # 构造函数
        super().__init__(config)  # 调用父类初始化
        self.config = config  # 保存配置对象
        self.cameras = make_cameras_from_configs(config.cameras)  # 根据配置实例化所有本地相机
        self._connected = False  # 连接状态标志
        self._lock = threading.Lock()  # 线程锁，保护共享状态字典的读写安全
        self._latest_state = None  # 缓存最新收到的ZMQ状态字典
        self._stop_evt = threading.Event()  # 线程停止事件标志

    def _depth_to_rgb_uint8(self, depth_mm: np.ndarray) -> np.ndarray:
            """将 (H, W, 1) 或 (H, W) 的 uint16 毫米深度图截断归一化并复制为 (H, W, 3) uint8"""
            if depth_mm.ndim == 3:
                depth_2d = depth_mm[..., 0]
            else:
                depth_2d = depth_mm

            d_float = depth_2d.astype(np.float32)
            d_min = self.config.depth_min_mm
            d_max = self.config.depth_max_mm

            # 1. 将传感器盲区/飞点（0值）视为最远背景（桌面深度），避免产生黑色噪点干扰
            invalid_mask = d_float <= 0.0
            d_float[invalid_mask] = d_max

            # 2. 截断到有效工作高度区间 [depth_min_mm, depth_max_mm]
            d_clipped = np.clip(d_float, d_min, d_max)

            # 3. 线性归一化到 [0, 255]（物体越高/离相机越近，数值越小/越暗；或用 1.0 - norm 让高处更亮）
            norm = (d_clipped - d_min) / max(d_max - d_min, 1e-6)
            gray_u8 = (norm * 255.0).astype(np.uint8)

            # 4. 复制为 3 通道 (H, W, 3)，直接适配 ACT 的 ResNet 3通道输入
            return np.repeat(gray_u8[..., np.newaxis], 3, axis=-1)

    @property  # 属性装饰器
    def observation_features(self) -> dict:  # 声明观测空间结构（LeRobot录数据/建网络必需）
        feats = {k: float for k in STATE_KEYS}
        for name, cam_cfg in self.config.cameras.items():
            feats[name] = (cam_cfg.height, cam_cfg.width, 3)
            # 若该相机开启了 use_depth，注册一个同分辨率的 3 通道深度虚拟视角
            if getattr(cam_cfg, "use_depth", False):
                feats[f"{name}_depth"] = (cam_cfg.height, cam_cfg.width, 3)
        return feats

    @property  # 属性装饰器
    def action_features(self) -> dict:  # 声明动作空间结构
        return {k: float for k in ACTION_KEYS}  # 14维动作均为float标量

    @property  # 属性装饰器
    def is_connected(self) -> bool:  # 返回当前是否已连接
        return self._connected  # 返回连接标志

    @property  # 属性装饰器
    def is_calibrated(self) -> bool:  # Piper X由底层驱动管理标定，此处恒为True
        return True  # 无需LeRobot侧二次标定

    def calibrate(self) -> None:  # 标定接口占位实现
        pass  # 无操作

    def configure(self) -> None:  # 配置接口占位实现
        pass  # 无操作

    def connect(self, calibrate: bool = True) -> None:  # 建立ZMQ与相机连接
        self._ctx = zmq.Context()  # 创建ZMQ上下文
        self._sub = self._ctx.socket(zmq.SUB)  # 创建SUB套接字接收状态
        self._sub.connect(self.config.zmq_state_addr)  # 连接到桥接节点的5555端口
        self._sub.setsockopt_string(zmq.SUBSCRIBE, "")  # 订阅所有消息
        self._sub.setsockopt(zmq.CONFLATE, 1)  # 仅保留最新一帧，避免读到过期状态

        self._pub = self._ctx.socket(zmq.PUB)  # 创建PUB套接字发送动作
        self._pub.connect(self.config.zmq_cmd_addr)  # 连接到桥接节点的5556端口

        self._stop_evt.clear()  # 清除停止标志
        self._rx_thread = threading.Thread(target=self._rx_loop, daemon=True)  # 创建后台接收线程
        self._rx_thread.start()  # 启动后台接收线程

        for cam in self.cameras.values():  # 遍历所有本地相机
            cam.connect()  # 打开相机流

        # 新增：等待收到桥接节点的首帧状态数据（最多等 3 秒）
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            with self._lock:
                if self._latest_state is not None:
                    break
            time.sleep(0.02)
        else:
            raise TimeoutError(
                f"3秒内未从 {self.config.zmq_state_addr} 收到数据，请确认 uma_lerobot_zmq_bridge.py 已启动"
            )
        
        self._connected = True  # 标记为已连接

    def _rx_loop(self):  # 后台线程：持续拉取最新状态
        while not self._stop_evt.is_set():  # 未收到停止信号前持续循环
            if self._sub.poll(timeout=50):  # 等待最多50ms看是否有新消息到达
                data = json.loads(self._sub.recv_string())  # 接收并解析JSON状态
                with self._lock:  # 加锁写入
                    self._latest_state = data  # 更新最新状态缓存

    def get_observation(self) -> dict:  # 读取当前一帧完整观测（位姿+图像）
        with self._lock:  # 加锁读取
            st = self._latest_state  # 获取最新状态快照
        if st is None:  # 如果还没收到桥接节点的任何数据
            raise RuntimeError("尚未收到来自 UMA_Control ZMQ 桥接的状态数据")  # 抛出异常提醒检查桥接节点

        obs = {k: float(v) for k, v in zip(STATE_KEYS, st["obs_ee"], strict=True)}
        for name, cam in self.cameras.items():
            # 1. 读取 RGB 帧
            obs[name] = cam.async_read()
            # 2. 如果相机开启了深度流，读取对齐后的深度帧并转为 (H, W, 3) uint8
            if getattr(cam, "use_depth", False):
                raw_depth = cam.read_latest_depth(max_age_ms=500)
                obs[f"{name}_depth"] = self._depth_to_rgb_uint8(raw_depth)
        return obs

    def send_action(self, action: dict) -> dict:  # 下发动作指令并返回实际限幅后的动作
        vec = []  # 存放待发送的14维浮点列表
        clipped_action = {}  # 存放限幅后的动作字典，供LeRobot记录真实执行动作
        for k in ACTION_KEYS:  # 按固定顺序遍历14个动作键
            val = float(action[k])  # 转为Python float
            if k.endswith(("_dx.pos", "_dy.pos", "_dz.pos")):  # 如果是平移增量
                val = max(-self.config.max_delta_pos, min(self.config.max_delta_pos, val))  # 裁剪到±max_delta_pos
            elif k.endswith(("_drx.pos", "_dry.pos", "_drz.pos")):  # 如果是旋转增量
                val = max(-self.config.max_delta_rot, min(self.config.max_delta_rot, val))  # 裁剪到±max_delta_rot
            elif k.endswith("gripper.pos"):  # 如果是夹爪指令
                val = max(0.0, min(0.07, val))  # 裁剪到Piper X夹爪物理范围[0.0, 0.07]米
            vec.append(val)  # 加入发送列表
            clipped_action[k] = val  # 记录裁剪后的值
        # 仅当 execute_actions=True（模型推理/策略控制阶段）时，才通过 ZMQ 发送控制指令
        if self.config.execute_actions:
            print(json.dumps({"action": vec, "reset": False}))
            self._pub.send_string(json.dumps({"action": vec, "reset": False}))  # 打包JSON并通过ZMQ发送给桥接节点
        else:
            print(json.dumps({"action": vec, "reset": False}))
        return clipped_action  # 返回实际下发的动作字典

    def reset_to_home(self) -> None:  # HIL-SERL回合结束时调用的复位方法
        with self._lock:  # 加锁读取
            st = self._latest_state  # 获取最新状态快照
        """一次性发送目标 Home 位姿给桥接节点，由桥接节点 200Hz Slerp 平滑插值"""
        if self.config.home_ee_pose is None:
            return
        
        target = [float(v) for v in self.config.home_ee_pose]
        assert len(target) == 14, "home_ee_pose 必须是 14 维 [左6D+左夹爪, 右6D+右夹爪]"

        if bool(st["is_intervention"]):
            self._pub.send_string(json.dumps({"stop_teleop": True}))
            time.sleep(0.1)

        duration = float(self.config.reset_duration_s)
        self._pub.send_string(json.dumps({
            "reset_to_ee": target,
            "duration": duration,
        }))
        # 等待桥接节点完成平滑插值
        time.sleep(duration + 0.2)
        time.sleep(8.0)

    def disconnect(self) -> None:  # 断开连接并清理资源
        self._stop_evt.set()  # 通知后台接收线程退出
        for cam in self.cameras.values():  # 遍历所有相机
            cam.disconnect()  # 关闭相机
        self._connected = False  # 更新连接标志