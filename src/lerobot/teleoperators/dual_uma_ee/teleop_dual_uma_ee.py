from dataclasses import dataclass  # 导入dataclass用于定义配置类
import json  # 用于JSON解析
import threading
import time  # 用于后台接收线程
import zmq  # 导入ZeroMQ

from lerobot.teleoperators.config import TeleoperatorConfig  # 导入遥操配置基类
from lerobot.teleoperators.teleoperator import Teleoperator  # 导入遥操抽象基类
from lerobot.teleoperators.utils import TeleopEvents  # 导入LeRobot标准遥操事件枚举
from lerobot.robots.dual_piper_x_ee.robot_dual_piper_x_ee import ACTION_KEYS  # 复用Follower的14维动作键名，确保严格对齐

import numpy as np
from scipy.spatial.transform import Rotation as R

def compute_delta_ee(prev_6d, curr_6d):
    """计算 curr_6d 相对上一拍 RL 步 prev_6d 的 6D 增量 [dx, dy, dz, drx, dry, drz]"""
    prev_p, prev_rv = np.array(prev_6d[:3]), np.array(prev_6d[3:6])
    curr_p, curr_rv = np.array(curr_6d[:3]), np.array(curr_6d[3:6])
    dp = curr_p - prev_p
    R_delta = R.from_rotvec(curr_rv).as_matrix() @ R.from_rotvec(prev_rv).as_matrix().T
    dr = R.from_matrix(R_delta).as_rotvec()
    return [*dp.tolist(), *dr.tolist()]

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
        self._seen_left_seq = None
        self._seen_right_seq = None
        self._prev_uma_abs = None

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

        curr_uma_abs = st["uma_abs"]  # [左6D, 左夹爪, 右6D, 右夹爪]
        is_int = bool(st["is_intervention"])

        # 未介入时，持续同步基准位姿，确保人类刚按下使能键的第一帧增量为 0，不会产生跳变
        if not is_int or self._prev_uma_abs is None:
            self._prev_uma_abs = list(curr_uma_abs)
            zero_vec = [0.0]*6 + [curr_uma_abs[6]] + [0.0]*6 + [curr_uma_abs[13]]
            return {k: float(v) for k, v in zip(ACTION_KEYS, zero_vec, strict=True)}

        # 介入中：计算本 RL 步相对于上一 RL 步的真实位移增量
        left_delta = compute_delta_ee(self._prev_uma_abs[0:6], curr_uma_abs[0:6])
        right_delta = compute_delta_ee(self._prev_uma_abs[7:13], curr_uma_abs[7:13])
        self._prev_uma_abs = list(curr_uma_abs)
        
        action_vec = (
            left_delta + [curr_uma_abs[6]]
            + right_delta + [curr_uma_abs[13]]
        )
        return {k: float(v) for k, v in zip(ACTION_KEYS, action_vec, strict=True)}

    def get_teleop_events(self) -> dict[TeleopEvents, bool]:  # 返回HIL-SERL人工介入与回合控制事件
        with self._lock:  # 加锁读取
            st = self._latest  # 获取最新数据快照
        if st is None:
            return {
                TeleopEvents.IS_INTERVENTION: False,
                TeleopEvents.TERMINATE_EPISODE: False,
                TeleopEvents.SUCCESS: False,
                TeleopEvents.RERECORD_EPISODE: False,
            }

        # 首次读取同步序列号，避免启动瞬间误触发
        if self._seen_left_seq is None:
            self._seen_left_seq = st["left_outside_seq"]
            self._seen_right_seq = st["right_outside_seq"]

        left_clicked = st["left_outside_seq"] != self._seen_left_seq
        right_clicked = st["right_outside_seq"] != self._seen_right_seq
        self._seen_left_seq = st["left_outside_seq"]
        self._seen_right_seq = st["right_outside_seq"]

        return {
            TeleopEvents.IS_INTERVENTION: bool(st["is_intervention"]),
            TeleopEvents.TERMINATE_EPISODE: left_clicked or right_clicked,
            TeleopEvents.SUCCESS: right_clicked,          # 右手外侧键：成功并结束本回合
            TeleopEvents.RERECORD_EPISODE: left_clicked,  # 左手外侧键：失败/重录本回合
        }

    def send_feedback(self, feedback: dict) -> None:  # 接收来自Follower的反馈（当前不使用）
        pass  # 无操作

    def disconnect(self) -> None:  # 断开连接
        self._stop_evt.set()  # 通知后台线程停止
        self._connected = False  # 更新连接标志