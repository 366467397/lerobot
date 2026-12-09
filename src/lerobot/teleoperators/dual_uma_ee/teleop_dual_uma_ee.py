from dataclasses import dataclass  # 导入dataclass用于定义配置类
import json  # 用于JSON解析
import threading
import time  # 用于后台接收线程
import zmq  # 导入ZeroMQ

from lerobot.teleoperators.config import TeleoperatorConfig  # 导入遥操配置基类
from lerobot.teleoperators.teleoperator import Teleoperator  # 导入遥操抽象基类
from lerobot.teleoperators.utils import TeleopEvents  # 导入LeRobot标准遥操事件枚举
from lerobot.robots.dual_piper_x_ee.robot_dual_piper_x_ee import ACTION_KEYS  # 复用Follower的14维动作键名，确保严格对齐


@TeleoperatorConfig.register_subclass("dual_uma_ee")  # 向LeRobot注册遥操设备类型名
@dataclass  # 声明为数据类
class DualUmaEEConfig(TeleoperatorConfig):  # 定义双臂UMA遥操配置类
    zmq_state_addr: str = "tcp://127.0.0.1:5555"  # 订阅桥接节点广播的ZMQ地址


class DualUmaEE(Teleoperator):  # 实现LeRobot标准Teleoperator子类
    config_class = DualUmaEEConfig  # 绑定配置类
    name = "dual_uma_ee"  # 遥操设备类型名称

    def __init__(self, config: DualUmaEEConfig):  # 构造函数
        super().__init__(config)  # 调用父类初始化
        self.config = config  # 保存配置
        self._connected = False  # 连接状态标志
        self._lock = threading.Lock()  # 线程锁，保护最新状态读写
        self._latest = None  # 缓存最新ZMQ数据包
        self._stop_evt = threading.Event()  # 线程停止事件

    @property  # 属性装饰器
    def action_features(self) -> dict:  # 声明遥操输出的动作空间结构
        return {k: float for k in ACTION_KEYS}  # 与Follower的14维增量动作完全一致

    @property  # 属性装饰器
    def feedback_features(self) -> dict:  # 声明力反馈等特征（当前不使用）
        return {}  # 返回空字典

    @property  # 属性装饰器
    def is_connected(self) -> bool:  # 返回连接状态
        return self._connected  # 返回连接标志

    @property  # 属性装饰器
    def is_calibrated(self) -> bool:  # 标定状态恒为True
        return True  # UMA编码器由底层驱动管理

    def calibrate(self) -> None:  # 标定占位方法
        pass  # 无操作

    def configure(self) -> None:  # 配置占位方法
        pass  # 无操作

    def connect(self, calibrate: bool = True) -> None:  # 建立ZMQ连接
        self._ctx = zmq.Context()  # 创建ZMQ上下文
        self._sub = self._ctx.socket(zmq.SUB)  # 创建SUB套接字
        self._sub.connect(self.config.zmq_state_addr)  # 连接到5555端口
        self._sub.setsockopt_string(zmq.SUBSCRIBE, "")  # 订阅所有消息
        self._sub.setsockopt(zmq.CONFLATE, 1)  # 仅保留最新一帧

        self._stop_evt.clear()  # 清除停止标志
        threading.Thread(target=self._rx_loop, daemon=True).start()  # 启动后台接收线程
        
        # 等待收到桥接节点首帧数据，避免录到全0绝对位姿
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            with self._lock:
                if self._latest is not None:
                    break
            time.sleep(0.02)
        else:
            raise TimeoutError(
                f"3秒内未从 {self.config.zmq_state_addr} 收到数据，请确认 uma_lerobot_zmq_bridge.py 已启动"
            )

        self._connected = True  # 标记为已连接

    def _rx_loop(self):  # 后台线程：持续更新最新UMA数据
        while not self._stop_evt.is_set():  # 未停止前循环
            if self._sub.poll(timeout=50):  # 最多等待50ms
                data = json.loads(self._sub.recv_string())  # 解析JSON
                with self._lock:  # 加锁写入
                    self._latest = data  # 更新缓存

    def get_action(self) -> dict:  # 返回当前帧UMA主臂的14维相对增量动作
        with self._lock:  # 加锁读取
            st = self._latest  # 获取最新数据快照
        if st is None:  # 尚未收到数据时返回全0增量，保证机械臂静止
            return {k: 0.0 for k in ACTION_KEYS}  # 返回零动作字典
        return {k: float(v) for k, v in zip(ACTION_KEYS, st["uma_abs"], strict=True)}  # 组装14维增量动作字典

    def get_teleop_events(self) -> dict[TeleopEvents, bool]:  # 返回HIL-SERL人工介入与回合控制事件
        with self._lock:  # 加锁读取
            st = self._latest  # 获取最新数据快照
        is_int = bool(st["is_intervention"]) if st is not None else False  # 读取UMA使能状态作为人工介入标志
        return {  # 返回LeRobot标准事件字典
            TeleopEvents.IS_INTERVENTION: is_int,  # True时HIL-SERL将控制权切给人类并存入Offline Buffer
            TeleopEvents.TERMINATE_EPISODE: False,  # 后续可绑定UMA手柄key1单击事件
            TeleopEvents.SUCCESS: False,  # 后续可绑定UMA手柄key2单击事件
            TeleopEvents.RERECORD_EPISODE: False,  # 后续可绑定UMA手柄key1双击事件
        }

    def send_feedback(self, feedback: dict) -> None:  # 接收来自Follower的反馈（当前不使用）
        pass  # 无操作

    def disconnect(self) -> None:  # 断开连接
        self._stop_evt.set()  # 通知后台线程停止
        self._connected = False  # 更新连接标志