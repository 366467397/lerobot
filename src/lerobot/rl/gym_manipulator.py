# !/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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

import logging
import time
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
import torch

from lerobot.cameras.orbbec import OrbbecCameraConfig
from lerobot.cameras import opencv  # noqa: F401
from lerobot.configs import parser
from lerobot.datasets import LeRobotDataset
from lerobot.envs import HILSerlRobotEnvConfig
from lerobot.model import RobotKinematics
from lerobot.processor import (
    AddBatchDimensionProcessorStep,
    AddTeleopActionAsComplimentaryDataStep,
    AddTeleopEventsAsInfoStep,
    DataProcessorPipeline,
    DeviceProcessorStep,
    EnvTransition,
    GripperPenaltyProcessorStep,
    GymHILAdapterProcessorStep,
    ImageCropResizeProcessorStep,
    InterventionActionProcessorStep,
    MapDeltaActionToRobotActionStep,
    MapTensorToDeltaActionDictStep,
    Numpy2TorchActionProcessorStep,
    RewardClassifierProcessorStep,
    RobotActionToPolicyActionProcessorStep,
    RobotObservation,
    TimeLimitProcessorStep,
    Torch2NumpyActionProcessorStep,
    TransitionKey,
    VanillaObservationProcessorStep,
    create_transition,
    identity_transition,
    YoloRewardProcessorStep,
)
from lerobot.robots import (  # noqa: F401
    RobotConfig,
    make_robot_from_config,
    dual_piper_x_ee,
)
from lerobot.robots.robot import Robot
from lerobot.robots.so_follower.robot_kinematic_processor import (
    EEBoundsAndSafety,
    EEReferenceAndDelta,
    ForwardKinematicsJointsToEEObservation,
    GripperVelocityToJoint,
    InverseKinematicsRLStep,
)
from lerobot.teleoperators import (
    gamepad,  # noqa: F401
    keyboard,  # noqa: F401
    make_teleoperator_from_config,
    dual_uma_ee,
)
from lerobot.robots.dual_piper_x_ee.robot_dual_piper_x_ee import ACTION_KEYS, STATE_KEYS
from lerobot.teleoperators.teleoperator import Teleoperator
from lerobot.teleoperators.utils import TeleopEvents
from lerobot.utils.constants import ACTION, DONE, OBS_IMAGES, OBS_STATE, REWARD
from lerobot.utils.import_utils import require_package
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import log_say

from .joint_observations_processor import JointVelocityProcessorStep, MotorCurrentProcessorStep

logging.basicConfig(level=logging.INFO)


@dataclass
class DatasetConfig:
    """Configuration for dataset creation and management."""

    repo_id: str
    task: str
    root: str | None = None
    num_episodes_to_record: int = 5
    replay_episode: int | None = None
    push_to_hub: bool = False


@dataclass
class GymManipulatorConfig:
    """Main configuration for gym manipulator environment."""

    env: HILSerlRobotEnvConfig
    dataset: DatasetConfig
    mode: str | None = None  # Either "record", "replay", None
    device: str = "cpu"


def reset_follower_position(robot_arm: Robot, target_position: np.ndarray) -> None:
    """Reset robot arm to target position using smooth trajectory."""
    current_position_dict = robot_arm.bus.sync_read("Present_Position")
    current_position = np.array(
        [current_position_dict[name] for name in current_position_dict], dtype=np.float32
    )
    trajectory = torch.from_numpy(
        np.linspace(current_position, target_position, 50)
    )  # NOTE: 30 is just an arbitrary number
    for pose in trajectory:
        action_dict = dict(zip(current_position_dict, pose, strict=False))
        robot_arm.bus.sync_write("Goal_Position", action_dict)
        precise_sleep(0.015)


class RobotEnv(gym.Env):
    """Gym environment for robotic control with human intervention support."""

    def __init__(
        self,
        robot: Robot,
        use_gripper: bool = False,
        display_cameras: bool = False,
    ) -> None:
        """Initialize robot environment with configuration options.

        Args:
            robot: Robot interface for hardware communication.
            use_gripper: Whether to include gripper in action space.
            display_cameras: Whether to show camera feeds during execution.
            reset_pose: Joint positions for environment reset.
            reset_time_s: Time to wait during reset.
        """
        super().__init__()

        self.robot = robot
        self.display_cameras = display_cameras

        # Connect to the robot if not already connected.
        if not self.robot.is_connected:
            self.robot.connect()

        self._image_keys = [
            k for k, v in self.robot.observation_features.items() if isinstance(v, tuple)
        ]

        self._setup_spaces()

    def _get_observation(self) -> RobotObservation:
        obs_dict = self.robot.get_observation()
        agent_pos = np.array([obs_dict[k] for k in STATE_KEYS], dtype=np.float32)
        images = {k: obs_dict[k] for k in self._image_keys}
        return {"agent_pos": agent_pos, "pixels": images}

    def _setup_spaces(self) -> None:
        """Configure observation and action spaces based on robot capabilities."""
        curr_obs = self._get_observation()
        obs_spaces = {
            f"{OBS_IMAGES}.{k}": gym.spaces.Box(
                low=0, high=255, shape=img.shape, dtype=np.uint8
            )
            for k, img in curr_obs["pixels"].items()
        }
        obs_spaces[OBS_STATE] = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(len(STATE_KEYS),), dtype=np.float32
        )
        self.observation_space = gym.spaces.Dict(obs_spaces)

        # 14维动作空间：前6维左臂增量+第7维左夹爪，后6维右臂增量+第14维右夹爪
        low = np.array([-0.02]*3 + [-0.1]*3 + [0.0] + [-0.02]*3 + [-0.1]*3 + [0.0], dtype=np.float32)
        high = np.array([0.02]*3 + [0.1]*3 + [0.07] + [0.02]*3 + [0.1]*3 + [0.07], dtype=np.float32)
        self.action_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[RobotObservation, dict[str, Any]]:
        super().reset(seed=seed, options=options)
        self.robot.reset_to_home()  # 通过 ZMQ 触发底层 2 秒平滑回零
        return self._get_observation(), {TeleopEvents.IS_INTERVENTION: False}

    def step(self, action) -> tuple[RobotObservation, float, bool, bool, dict[str, Any]]:
        """Execute one environment step with given action."""
        act_arr = action.detach().cpu().numpy() if isinstance(action, torch.Tensor) else action
        act_arr = act_arr.squeeze()  # 将 (1, 14) 压缩为 (14,)
        action_dict = {k: float(v) for k, v in zip(ACTION_KEYS, act_arr, strict=True)}
        self.robot.send_action(action_dict)

        obs = self._get_observation()
        if self.display_cameras:
            self.render()

        reward = 0.0
        terminated = False
        truncated = False

        return (
            obs,
            reward,
            terminated,
            truncated,
            {TeleopEvents.IS_INTERVENTION: False},
        )

    def render(self) -> None:
        """Display robot camera feeds."""
        import cv2
        obs = self._get_observation()
        for k, img in obs["pixels"].items():
            cv2.imshow(k, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.waitKey(1)

    def close(self) -> None:
        """Close environment and disconnect robot."""
        if self.robot.is_connected:
            self.robot.disconnect()


def make_robot_env(cfg: HILSerlRobotEnvConfig) -> tuple[gym.Env, Any]:
    """Create robot environment from configuration.

    Args:
        cfg: Environment configuration.

    Returns:
        Tuple of (gym environment, teleoperator device).
    """
    # Check if this is a GymHIL simulation environment
    assert cfg.robot is not None and cfg.teleop is not None
    robot = make_robot_from_config(cfg.robot)
    teleop_device = make_teleoperator_from_config(cfg.teleop)
    teleop_device.connect()

    display_cameras = (
        cfg.processor.observation.display_cameras if cfg.processor.observation is not None else False
    )
    env = RobotEnv(robot=robot, display_cameras=display_cameras)
    return env, teleop_device


def make_processors(
    env: gym.Env, teleop_device: Teleoperator | None, cfg: HILSerlRobotEnvConfig, device: str = "cpu"
) -> tuple[
    DataProcessorPipeline[EnvTransition, EnvTransition], DataProcessorPipeline[EnvTransition, EnvTransition]
]:
    """Create environment and action processors.

    Args:
        env: Robot environment instance.
        teleop_device: Teleoperator device for intervention.
        cfg: Processor configuration.
        device: Target device for computations.

    Returns:
        Tuple of (environment processor, action processor).
    """
    terminate_on_success = (
        cfg.processor.reset.terminate_on_success if cfg.processor.reset is not None else True
    )

    env_pipeline_steps = [VanillaObservationProcessorStep()]

    # 追加关节速度估算 追加电机电流读取
    # if cfg.processor.observation is not None:
    #     if cfg.processor.observation.add_joint_velocity_to_observation:
    #         env_pipeline_steps.append(JointVelocityProcessorStep(dt=1.0 / cfg.fps))
    #     if cfg.processor.observation.add_current_to_observation:
    #         env_pipeline_steps.append(MotorCurrentProcessorStep(robot=env.robot))

    env_pipeline_steps.append(
        YoloRewardProcessorStep(
            image_key="observation.images.top",
            target_class_id=1,
            conf_threshold=0.6,
            success_reward=1.0,
            terminate_on_success=terminate_on_success,
        )
    )

    # if cfg.processor.image_preprocessing is not None:
    #     env_pipeline_steps.append(
    #         ImageCropResizeProcessorStep(
    #             crop_params_dict=cfg.processor.image_preprocessing.crop_params_dict,
    #             resize_size=cfg.processor.image_preprocessing.resize_size,
    #         )
    #     )

    # Add time limit processor if reset config exists
    if cfg.processor.reset is not None:
        env_pipeline_steps.append(
            TimeLimitProcessorStep(max_episode_steps=int(cfg.processor.reset.control_time_s * cfg.fps))
        )

    # Add gripper penalty processor if gripper config exists and enabled
    # Only add if max_gripper_pos is explicitly configured (required for normalization)
    # if (
    #     cfg.processor.gripper is not None
    #     and cfg.processor.gripper.use_gripper
    #     and cfg.processor.max_gripper_pos is not None
    # ):
    #     env_pipeline_steps.append(
    #         GripperPenaltyProcessorStep(
    #             penalty=cfg.processor.gripper.gripper_penalty,
    #             max_gripper_pos=cfg.processor.max_gripper_pos,
    #         )
    #     )

    # if (
    #     cfg.processor.reward_classifier is not None
    #     and cfg.processor.reward_classifier.pretrained_path is not None
    # ):
    #     env_pipeline_steps.append(
    #         RewardClassifierProcessorStep(
    #             pretrained_path=cfg.processor.reward_classifier.pretrained_path,
    #             device=device,
    #             success_threshold=cfg.processor.reward_classifier.success_threshold,
    #             success_reward=cfg.processor.reward_classifier.success_reward,
    #             trust_remote_code=cfg.processor.reward_classifier.trust_remote_code,
    #             terminate_on_success=terminate_on_success,
    #         )
    #     )

    env_pipeline_steps.append(AddBatchDimensionProcessorStep())
    env_pipeline_steps.append(DeviceProcessorStep(device=device))

    action_pipeline_steps = [
        AddTeleopActionAsComplimentaryDataStep(teleop_device=teleop_device),
        AddTeleopEventsAsInfoStep(teleop_device=teleop_device),
        InterventionActionProcessorStep(
            use_gripper=cfg.processor.gripper.use_gripper if cfg.processor.gripper is not None else False,
            terminate_on_success=terminate_on_success,
        ),
    ]

    return DataProcessorPipeline(
        steps=env_pipeline_steps, to_transition=identity_transition, to_output=identity_transition
    ), DataProcessorPipeline(
        steps=action_pipeline_steps, to_transition=identity_transition, to_output=identity_transition
    )


def step_env_and_process_transition(
    env: gym.Env,
    transition: EnvTransition,
    action: torch.Tensor,
    env_processor: DataProcessorPipeline[EnvTransition, EnvTransition],
    action_processor: DataProcessorPipeline[EnvTransition, EnvTransition],
) -> EnvTransition:
    """
    Execute one step with processor pipeline.

    Args:
        env: The robot environment
        transition: Current transition state
        action: Action to execute
        env_processor: Environment processor
        action_processor: Action processor

    Returns:
        Processed transition with updated state.
    """

    # Create action transition
    transition[TransitionKey.ACTION] = action
    transition[TransitionKey.OBSERVATION] = (
        env.get_raw_joint_positions() if hasattr(env, "get_raw_joint_positions") else {}
    )
    processed_action_transition = action_processor(transition)
    processed_action = processed_action_transition[TransitionKey.ACTION]

    obs, reward, terminated, truncated, info = env.step(processed_action)

    reward = reward + processed_action_transition[TransitionKey.REWARD]
    terminated = terminated or processed_action_transition[TransitionKey.DONE]
    truncated = truncated or processed_action_transition[TransitionKey.TRUNCATED]
    complementary_data = processed_action_transition[TransitionKey.COMPLEMENTARY_DATA].copy()

    if hasattr(env, "get_raw_joint_positions"):
        raw_joint_positions = env.get_raw_joint_positions()
        if raw_joint_positions is not None:
            complementary_data["raw_joint_positions"] = raw_joint_positions

    # Merge env and action-processor info: env wins for str keys, action-processor
    # wins for `TeleopEvents` enum keys
    action_info = processed_action_transition[TransitionKey.INFO]
    new_info = info.copy()
    for key, value in action_info.items():
        if isinstance(key, TeleopEvents):
            new_info[key] = value

    new_transition = create_transition(
        observation=obs,
        action=processed_action,
        reward=reward,
        done=terminated,
        truncated=truncated,
        info=new_info,
        complementary_data=complementary_data,
    )
    new_transition = env_processor(new_transition)

    return new_transition


def reset_and_build_transition(
    env: gym.Env,
    env_processor: DataProcessorPipeline[EnvTransition, EnvTransition],
    action_processor: DataProcessorPipeline[EnvTransition, EnvTransition],
) -> EnvTransition:
    """Reset env + processors and return the first env-processed transition."""
    obs, info = env.reset()
    env_processor.reset()
    action_processor.reset()
    complementary_data: dict[str, Any] = {}
    if hasattr(env, "get_raw_joint_positions"):
        raw_joint_positions = env.get_raw_joint_positions()
        if raw_joint_positions is not None:
            complementary_data["raw_joint_positions"] = raw_joint_positions
    transition = create_transition(observation=obs, info=info, complementary_data=complementary_data)
    return env_processor(data=transition)


def control_loop(
    env: gym.Env,
    env_processor: DataProcessorPipeline[EnvTransition, EnvTransition],
    action_processor: DataProcessorPipeline[EnvTransition, EnvTransition],
    teleop_device: Teleoperator,
    cfg: GymManipulatorConfig,
) -> None:
    """Main control loop for robot environment interaction.
    if cfg.mode == "record": then a dataset will be created and recorded

    Args:
     env: The robot environment
     env_processor: Environment processor
     action_processor: Action processor
     teleop_device: Teleoperator device
     cfg: gym_manipulator configuration
    """
    dt = 1.0 / cfg.env.fps

    logging.info(f"Starting control loop at {cfg.env.fps} FPS (mode={cfg.mode})")

    transition = reset_and_build_transition(env, env_processor, action_processor)

    # Determine if gripper is used
    # use_gripper = cfg.env.processor.gripper.use_gripper if cfg.env.processor.gripper is not None else True

    dataset = None
    if cfg.mode == "record":
        # 2. 显式声明 14 维动作特征与状态特征，与 DualPiperXEE / DualUmaEE 严格对齐
        features = {
            ACTION: {"dtype": "float32", "shape": (len(ACTION_KEYS),), "names": ACTION_KEYS},
            REWARD: {"dtype": "float32", "shape": (1,), "names": None},
            DONE: {"dtype": "bool", "shape": (1,), "names": None},
        }

        # if use_gripper:
        #     features["complementary_info.discrete_penalty"] = {
        #         "dtype": "float32",
        #         "shape": (1,),
        #         "names": ["discrete_penalty"],
        #     }

        for key, value in transition[TransitionKey.OBSERVATION].items():
            if key == OBS_STATE:
                features[key] = {
                    "dtype": "float32",
                    "shape": value.squeeze(0).shape,
                    "names": STATE_KEYS,
                }
            elif "image" in key:
                features[key] = {
                    "dtype": "video",
                    "shape": value.squeeze(0).shape,
                    "names": ["channels", "height", "width"],
                }

        # Create dataset
        dataset = LeRobotDataset.create(
            cfg.dataset.repo_id,
            cfg.env.fps,
            root=cfg.dataset.root,
            use_videos=True,
            image_writer_threads=4,
            image_writer_processes=0,
            features=features,
        )

    episode_idx = 0
    episode_step = 0
    episode_start_time = time.perf_counter()

    try:
        while episode_idx < cfg.dataset.num_episodes_to_record:
            step_start_time = time.perf_counter()

            observation = {
                k: v.squeeze(0).cpu()
                for k, v in transition[TransitionKey.OBSERVATION].items()
                if isinstance(v, torch.Tensor)
            }

            # 4. 构造 14 维默认静止动作（未按下 UMA 使能键时使用）：
            #    双臂 6D 增量为 0，左右夹爪保持当前真实开合度（防止松开使能键时夹爪误动作）
            curr_state = observation[OBS_STATE]
            neutral_action = torch.zeros(len(ACTION_KEYS), dtype=torch.float32)
            neutral_action[6] = curr_state[6]    # left_gripper.pos
            neutral_action[13] = curr_state[13]  # right_gripper.pos

            transition = step_env_and_process_transition(
                env=env,
                transition=transition,
                action=neutral_action,
                env_processor=env_processor,
                action_processor=action_processor,
            )
            terminated = transition.get(TransitionKey.DONE, False)
            truncated = transition.get(TransitionKey.TRUNCATED, False)
            info = transition.get(TransitionKey.INFO, {})
            is_intervention = bool(info.get(TeleopEvents.IS_INTERVENTION, False))
            rerecord_episode = bool(info.get(TeleopEvents.RERECORD_EPISODE, False))

            # 6. 录制数据帧（仅在人工遥操介入中，或触发回合结束/成功信号时写入，过滤发呆静止帧）
            if cfg.mode == "record" and dataset is not None:
                if is_intervention or terminated or truncated:
                    # InterventionActionProcessorStep 已将实际执行的 14 维动作存入 teleop_action
                    executed_action = transition[TransitionKey.COMPLEMENTARY_DATA].get(
                        "teleop_action", transition[TransitionKey.ACTION]
                    )
                    frame = {
                        **observation,
                        ACTION: executed_action.detach().cpu().to(torch.float32),
                        REWARD: np.array([transition[TransitionKey.REWARD]], dtype=np.float32),
                        DONE: np.array([terminated or truncated], dtype=bool),
                        "task": cfg.dataset.task,
                    }
                    dataset.add_frame(frame)
                    episode_step += 1

            # 7. 回合结束处理（右手外侧键成功结束 / 左手外侧键重录 / 达到最大步数截断）
            if terminated or truncated:
                episode_time = time.perf_counter() - episode_start_time
                logging.info(
                    f"Episode {episode_idx} ended: steps={episode_step}, "
                    f"time={episode_time:.1f}s, reward={transition[TransitionKey.REWARD]}, "
                    f"rerecord={rerecord_episode}"
                )

                if cfg.mode == "record" and dataset is not None:
                    if rerecord_episode or episode_step == 0:
                        # 按下左手外侧键，或本回合未录到任何有效帧 -> 清空缓冲区重录本回合
                        logging.info(f"Discard & re-recording episode {episode_idx}")
                        dataset.clear_episode_buffer()
                    else:
                        # 按下右手外侧键（或正常结束） -> 保存本回合并推进索引
                        logging.info(f"Saving episode {episode_idx}")
                        dataset.save_episode()
                        episode_idx += 1
                else:
                    # 非录制模式（纯联调测试），直接推进回合计数
                    episode_idx += 1

                # 重置计步器并驱动双臂平滑回零，准备下一回合
                episode_step = 0
                episode_start_time = time.perf_counter()
                if episode_idx < cfg.dataset.num_episodes_to_record:
                    transition = reset_and_build_transition(env, env_processor, action_processor)

                # Reset for new episode
                transition = reset_and_build_transition(env, env_processor, action_processor)

            # Maintain fps timing
            precise_sleep(max(dt - (time.perf_counter() - step_start_time), 0.0))
    finally:
        if dataset is not None:
            if dataset.writer is not None and dataset.writer.image_writer is not None:
                logging.info("Waiting for image writer to finish...")
                dataset.writer.image_writer.stop()
            dataset.finalize()


def replay_trajectory(
    env: gym.Env, action_processor: DataProcessorPipeline, cfg: GymManipulatorConfig
) -> None:
    """Replay recorded trajectory on robot environment."""
    assert cfg.dataset.replay_episode is not None, "Replay episode must be provided for replay"

    dataset = LeRobotDataset(
        cfg.dataset.repo_id,
        root=cfg.dataset.root,
        episodes=[cfg.dataset.replay_episode],
        download_videos=False,
    )
    actions = dataset.select_columns(ACTION)

    _, info = env.reset()

    for action_data in actions:
        start_time = time.perf_counter()
        transition = create_transition(
            observation=env.get_raw_joint_positions() if hasattr(env, "get_raw_joint_positions") else {},
            action=action_data[ACTION],
        )
        transition = action_processor(transition)
        env.step(transition[TransitionKey.ACTION])
        precise_sleep(max(1 / cfg.env.fps - (time.perf_counter() - start_time), 0.0))


@parser.wrap()
def main(cfg: GymManipulatorConfig) -> None:
    """Main entry point for gym manipulator script."""
    env, teleop_device = make_robot_env(cfg.env)
    env_processor, action_processor = make_processors(env, teleop_device, cfg.env, cfg.device)

    print("Environment observation space:", env.observation_space)
    print("Environment action space:", env.action_space)
    print("Environment processor:", env_processor)
    print("Action processor:", action_processor)

    if cfg.mode == "replay":
        replay_trajectory(env, action_processor, cfg)
        exit()

    control_loop(env, env_processor, action_processor, teleop_device, cfg)


if __name__ == "__main__":
    main()
