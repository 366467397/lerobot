from dataclasses import dataclass, field  # 导入dataclass用于定义LeRobot配置类
import json  # 用于JSON编解码
import threading  # 用于后台线程异步接收ZMQ状态
import time  # 用于复位等待
import zmq  # 导入ZeroMQ

from lerobot.cameras import CameraConfig, make_cameras_from_configs  # 导入LeRobot相机配置与工厂函数
from lerobot.robots.config import RobotConfig  # 导入LeRobot机器人配置基类
from lerobot.robots.robot import Robot  # 导入LeRobot机器人抽象基类

STATE_KEYS = [  # 定义14维观测状态的键名（与数据集特征对齐）
    "left_ee.x", "left_ee.y", "left_ee.z", "left_ee.rx", "left_ee.ry", "left_ee.rz", "left_gripper.pos",  # 左臂末端位姿+夹爪
    "right_ee.x", "right_ee.y", "right_ee.z", "right_ee.rx", "right_ee.ry", "right_ee.rz", "right_gripper.pos",  # 右臂末端位姿+夹爪
]
ACTION_KEYS = [  # 定义14维动作空间的键名（相对增量+夹爪）
    "left_ee.dx", "left_ee.dy", "left_ee.dz", "left_ee.drx", "left_ee.dry", "left_ee.drz", "left_gripper.pos",  # 左臂末端增量+夹爪
    "right_ee.dx", "right_ee.dy", "right_ee.dz", "right_ee.drx", "right_ee.dry", "right_ee.drz", "right_gripper.pos",  # 右臂末端增量+夹爪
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

    @property  # 属性装饰器
    def observation_features(self) -> dict:  # 声明观测空间结构（LeRobot录数据/建网络必需）
        feats = {k: float for k in STATE_KEYS}  # 14维本体状态均为float标量
        for name, cam_cfg in self.config.cameras.items():  # 遍历所有配置的相机
            feats[name] = (cam_cfg.height, cam_cfg.width, 3)  # 注册图像特征形状(H, W, 3)
        return feats  # 返回完整观测特征字典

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

        obs = {k: float(v) for k, v in zip(STATE_KEYS, st["obs_ee"], strict=True)}  # 组装14维末端位姿字典
        for name, cam in self.cameras.items():  # 遍历所有相机
            obs[name] = cam.async_read()  # 异步读取最新一帧图像数组
        return obs  # 返回观测字典

    def send_action(self, action: dict) -> dict:  # 下发动作指令并返回实际限幅后的动作
        vec = []  # 存放待发送的14维浮点列表
        clipped_action = {}  # 存放限幅后的动作字典，供LeRobot记录真实执行动作
        for k in ACTION_KEYS:  # 按固定顺序遍历14个动作键
            val = float(action[k])  # 转为Python float
            # if k.endswith((".dx", ".dy", ".dz")):  # 如果是平移增量
            #     val = max(-self.config.max_delta_pos, min(self.config.max_delta_pos, val))  # 裁剪到±max_delta_pos
            # elif k.endswith((".drx", ".dry", ".drz")):  # 如果是旋转增量
            #     val = max(-self.config.max_delta_rot, min(self.config.max_delta_rot, val))  # 裁剪到±max_delta_rot
            # elif k.endswith("gripper.pos"):  # 如果是夹爪指令
            #     val = max(0.0, min(0.07, val))  # 裁剪到Piper X夹爪物理范围[0.0, 0.07]米
            vec.append(val)  # 加入发送列表
            clipped_action[k] = val  # 记录裁剪后的值
        # 仅当 execute_actions=True（模型推理/策略控制阶段）时，才通过 ZMQ 发送控制指令
        if self.config.execute_actions:
            self._pub.send_string(json.dumps({"action": vec, "reset": False}))  # 打包JSON并通过ZMQ发送给桥接节点
        return clipped_action  # 返回实际下发的动作字典

    def reset_to_home(self) -> None:  # HIL-SERL回合结束时调用的复位方法
        """供 HIL-SERL 回合结束复位调用"""  # 方法说明
        self._pub.send_string(json.dumps({"reset": True}))  # 发送复位指令给桥接节点
        time.sleep(2.2)  # 等待底层完成2秒平滑插值复位后再返回

    def disconnect(self) -> None:  # 断开连接并清理资源
        self._stop_evt.set()  # 通知后台接收线程退出
        for cam in self.cameras.values():  # 遍历所有相机
            cam.disconnect()  # 关闭相机
        self._connected = False  # 更新连接标志