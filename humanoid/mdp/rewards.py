# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""人形机器人奖励函数相关的模块

该模块包含了用于人形机器人强化学习环境中各种奖励计算的函数和类。
奖励函数是强化学习算法的核心部分，它们引导智能体学习期望的行为模式。

主要功能包括：
- 姿态保持奖励（如直立姿态奖励）
- 目标导向奖励（如朝向目标的奖励）
- 进度奖励（基于距离目标的改善程度）
- 关节限制惩罚（避免关节超出安全范围）
- 功率消耗惩罚（模拟能量效率要求）
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import isaaclab.utils.string as string_utils
from isaaclab.assets import Articulation
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg

# 导入观测模块，用于获取机器人的状态信息
from . import observations as obs

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def upright_posture_bonus(
    env: ManagerBasedRLEnv, threshold: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """奖励保持直立姿态的行为。
    
    当机器人的上方向量在世界坐标系Z轴上的投影超过阈值时给予奖励。
    这鼓励机器人保持直立状态，防止摔倒。
    
    Args:
        env: 基于管理器的强化学习环境实例
        threshold: 奖励阈值，当投影值大于此值时给予奖励
        asset_cfg: 场景实体配置，默认为名称为"robot"的实体
        
    Returns:
        torch.Tensor: 奖励值张量，形状为(env.num_envs,)，满足条件时为1.0，否则为0.0
    """
    # 获取基座上方向量在世界坐标系Z轴上的投影
    up_proj = obs.base_up_proj(env, asset_cfg).squeeze(-1)
    # 当投影值大于阈值时返回1.0，否则返回0.0
    return (up_proj > threshold).float()


def move_to_target_bonus(
    env: ManagerBasedRLEnv,
    threshold: float,
    target_pos: tuple[float, float, float],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """奖励朝向目标方向移动的行为。
    
    根据机器人前向向量在朝向目标方向上的投影给予奖励。
    投影值越大奖励越高，鼓励机器人面向目标。
    
    Args:
        env: 基于管理器的强化学习环境实例
        threshold: 奖励阈值
        target_pos: 目标位置坐标 (x, y, z)
        asset_cfg: 场景实体配置，默认为名称为"robot"的实体
        
    Returns:
        torch.Tensor: 奖励值张量，形状为(env.num_envs,)
    """
    # 获取基座前向向量在到目标方向上的投影
    heading_proj = obs.base_heading_proj(env, target_pos, asset_cfg).squeeze(-1)
    # 当投影值大于阈值时返回1.0，否则按比例返回投影值除以阈值
    return torch.where(heading_proj > threshold, 1.0, heading_proj / threshold)


class progress_reward(ManagerTermBase):
    """基于朝向目标进度的奖励类。
    
    通过比较当前步和前一步到目标的距离变化来计算奖励。
    距离减少越多奖励越高，距离增加则给予惩罚。
    """

    def __init__(self, env: ManagerBasedRLEnv, cfg: RewardTermCfg):
        """初始化进度奖励类。
        
        Args:
            env: 基于管理器的强化学习环境实例
            cfg: 奖励项配置对象
        """
        # 初始化基类
        super().__init__(cfg, env)
        # 创建历史缓冲区，存储潜在函数值（到目标距离的负值除以时间步长）
        self.potentials = torch.zeros(env.num_envs, device=env.device)
        self.prev_potentials = torch.zeros_like(self.potentials)

    def reset(self, env_ids: torch.Tensor):
        """重置指定环境的奖励状态。
        
        在环境重置时调用，重新计算初始的潜在函数值。
        
        Args:
            env_ids: 需要重置的环境索引列表
        """
        # 提取使用的实体（启用类型提示）
        asset: Articulation = self._env.scene["robot"]
        # 计算到目标位置的向量
        target_pos = torch.tensor(self.cfg.params["target_pos"], device=self.device)
        to_target_pos = target_pos - asset.data.root_pos_w[env_ids, :3]
        # 计算潜在函数值：负的到目标距离除以时间步长
        self.potentials[env_ids] = -torch.norm(to_target_pos, p=2, dim=-1) / self._env.step_dt
        self.prev_potentials[env_ids] = self.potentials[env_ids]

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        target_pos: tuple[float, float, float],
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        """计算进度奖励值。
        
        通过比较当前潜在函数值与前一步潜在函数值的差值得到奖励。
        
        Args:
            env: 基于管理器的强化学习环境实例
            target_pos: 目标位置坐标 (x, y, z)
            asset_cfg: 场景实体配置，默认为名称为"robot"的实体
            
        Returns:
            torch.Tensor: 进度奖励值张量，形状为(env.num_envs,)
        """
        # 提取使用的实体（启用类型提示）
        asset: Articulation = env.scene[asset_cfg.name]
        # 计算到目标位置的向量
        target_pos = torch.tensor(target_pos, device=env.device)
        to_target_pos = target_pos - asset.data.root_pos_w[:, :3]
        # 忽略Z轴分量，只考虑水平面内的距离
        to_target_pos[:, 2] = 0.0
        # 更新历史缓冲区并计算新的潜在函数值
        self.prev_potentials[:] = self.potentials[:]
        self.potentials[:] = -torch.norm(to_target_pos, p=2, dim=-1) / env.step_dt

        # 返回潜在函数值的差值作为奖励
        return self.potentials - self.prev_potentials


class joint_pos_limits_penalty_ratio(ManagerTermBase):
    """基于齿轮比加权的关节位置限制违反惩罚类。
    
    当关节位置超出软限制范围时，根据齿轮比给予相应的惩罚。
    齿轮比较大的关节违反限制时惩罚更重，因为它们对整体行为影响更大。
    """

    def __init__(self, env: ManagerBasedRLEnv, cfg: RewardTermCfg):
        """初始化关节位置限制惩罚类。
        
        Args:
            env: 基于管理器的强化学习环境实例
            cfg: 奖励项配置对象，必须包含gear_ratio参数
        """
        # 添加默认参数
        asset_cfg = cfg.params.get("asset_cfg", SceneEntityCfg("robot"))
        # 提取使用的实体（启用类型提示）
        asset: Articulation = env.scene[asset_cfg.name]

        # 解析每个关节的齿轮比
        self.gear_ratio = torch.ones(env.num_envs, asset.num_joints, device=env.device)
        index_list, _, value_list = string_utils.resolve_matching_names_values(
            cfg.params["gear_ratio"], asset.joint_names
        )
        self.gear_ratio[:, index_list] = torch.tensor(value_list, device=env.device)
        # 对齿轮比进行归一化处理
        self.gear_ratio_scaled = self.gear_ratio / torch.max(self.gear_ratio)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        threshold: float,
        gear_ratio: dict[str, float],
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        """计算关节位置限制违反的惩罚值。
        
        Args:
            env: 基于管理器的强化学习环境实例
            threshold: 惩罚阈值，关节位置超过此阈值开始惩罚
            gear_ratio: 各关节齿轮比字典
            asset_cfg: 场景实体配置，默认为名称为"robot"的实体
            
        Returns:
            torch.Tensor: 惩罚值张量，形状为(env.num_envs,)
        """
        # 提取使用的实体（启用类型提示）
        asset: Articulation = env.scene[asset_cfg.name]
        # 对关节位置进行归一化变换到[0, 1]范围
        joint_pos_scaled = math_utils.scale_transform(
            asset.data.joint_pos, asset.data.soft_joint_pos_limits[..., 0], asset.data.soft_joint_pos_limits[..., 1]
        )
        # 根据齿轮比缩放违规量
        violation_amount = (torch.abs(joint_pos_scaled) - threshold) / (1 - threshold)
        violation_amount = violation_amount * self.gear_ratio_scaled

        # 计算总惩罚值：只对超过阈值的关节进行惩罚，并累加所有关节的惩罚
        return torch.sum((torch.abs(joint_pos_scaled) > threshold) * violation_amount, dim=-1)


class power_consumption(ManagerTermBase):
    """动作功率消耗惩罚类。
    
    计算执行动作用的功率，即命令扭矩乘以关节速度。
    该惩罚鼓励智能体学习节能的行为策略。
    """

    def __init__(self, env: ManagerBasedRLEnv, cfg: RewardTermCfg):
        """初始化功率消耗惩罚类。
        
        Args:
            env: 基于管理器的强化学习环境实例
            cfg: 奖励项配置对象，必须包含gear_ratio参数
        """
        # 添加默认参数
        asset_cfg = cfg.params.get("asset_cfg", SceneEntityCfg("robot"))
        # 提取使用的实体（启用类型提示）
        asset: Articulation = env.scene[asset_cfg.name]

        # 解析每个关节的齿轮比
        self.gear_ratio = torch.ones(env.num_envs, asset.num_joints, device=env.device)
        index_list, _, value_list = string_utils.resolve_matching_names_values(
            cfg.params["gear_ratio"], asset.joint_names
        )
        self.gear_ratio[:, index_list] = torch.tensor(value_list, device=env.device)
        # 对齿轮比进行归一化处理
        self.gear_ratio_scaled = self.gear_ratio / torch.max(self.gear_ratio)

    def __call__(
        self, env: ManagerBasedRLEnv, gear_ratio: dict[str, float], asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
    ) -> torch.Tensor:
        """计算功率消耗惩罚值。
        
        功率计算公式：P = τ × ω （扭矩乘以角速度）
        
        Args:
            env: 基于管理器的强化学习环境实例
            gear_ratio: 各关节齿轮比字典
            asset_cfg: 场景实体配置，默认为名称为"robot"的实体
            
        Returns:
            torch.Tensor: 功率消耗惩罚值张量，形状为(env.num_envs,)
        """
        # 提取使用的实体（启用类型提示）
        asset: Articulation = env.scene[asset_cfg.name]
        # 计算功率消耗：动作（关节扭矩）× 关节速度 × 齿轮比，然后求绝对值之和
        return torch.sum(torch.abs(env.action_manager.action * asset.data.joint_vel * self.gear_ratio_scaled), dim=-1)



    # --- COM 高度稳定 ---
def com_height_error(env, target_height, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    robot = env.scene[asset_cfg.name]
    com = robot.data.root_pos_w[:, 2]
    return -torch.square(com - target_height)

# --- 基座线速度惩罚 ---
def base_lin_vel_error(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    robot = env.scene[asset_cfg.name]
    lin_vel = robot.data.root_lin_vel_w
    return -torch.sum(lin_vel[:, :2] ** 2, dim=-1)  # 只惩罚XY方向漂移

# --- 基座角速度惩罚 ---
def base_ang_vel_error(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    robot = env.scene[asset_cfg.name]
    ang_vel = robot.data.root_ang_vel_w
    return -torch.sum(ang_vel ** 2, dim=-1)
# --- 力矩惩罚 ---
def joint_torques_l2_error(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    robot = env.scene[asset_cfg.name]
    torques = robot.data.applied_torque
    return -torch.sum(torques ** 2, dim=-1)
# --- 动作变化率惩罚 ---
def action_rate_l2_error(env):
    # 获取当前动作和上一动作
    current_action = env.action_manager.action
    if not hasattr(env, "prev_action"):
        env.prev_action = torch.zeros_like(current_action)
    diff = current_action - env.prev_action
    env.prev_action = current_action.clone()
    return -torch.sum(diff ** 2, dim=-1)

def stand_reward(
    env,
    stand_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    height_coeff: float = 5.0,
    orientation_coeff: float = 2.0,
):
    """改进的站立奖励：同时鼓励高度和躯干竖直"""
    robot = env.scene[asset_cfg.name]
    
    # 1. 高度误差（越接近 stand_height 越好）
    height_error = torch.abs(robot.data.root_pos_w[:, 2] - stand_height)
    
    # 2. 姿态误差：使用 projected gravity 或直接计算 tilt
    # 方法 A：使用 projected gravity（推荐，无奇点）
    # projected_gravity = robot.data.projected_gravity  # shape [N, 3], z≈-1 when upright
    # orientation_error = torch.norm(projected_gravity[:, :2], dim=1)  # x,y deviation from [0,0,-1]
    
    # 方法 B：若你有 root orientation as quat
    quat = robot.data.root_quat_w
    # 计算 pitch 和 roll（简化版，假设小角度）
    pitch = torch.atan2(2 * (quat[:, 0] * quat[:, 1] + quat[:, 3] * quat[:, 2]),
                        1 - 2 * (quat[:, 1]**2 + quat[:, 2]**2))
    roll = torch.asin(2 * (quat[:, 0] * quat[:, 2] - quat[:, 3] * quat[:, 1]))
    orientation_error = torch.abs(pitch) + torch.abs(roll)
    
    # 3. 组合奖励：指数衰减形式，平滑且梯度友好
    reward = torch.exp(
        -height_coeff * height_error 
        -orientation_coeff * orientation_error
    )
    
    return reward

# --- 存活奖励 ---
def alive_bonus(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """存活奖励函数，鼓励智能体保持在有效的状态中
    
    Args:
        env: 环境实例
        asset_cfg: 机器人资产配置
        
    Returns:
        奖励值张量 - 只要机器人还"活着"（未跌倒）就给予固定奖励
    """
    # 只要机器人还存在（未因为跌倒等原因终止），就给予奖励
    # 这个函数本身在回合结束时不会被调用，所以只要被调用就给予奖励
    return torch.ones(env.num_envs, device=env.device)

def joint_position_reward(
    env, 
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    weight: float = 0.1,          # ←←← 关键：可调权重
    target: torch.Tensor = None   # 可选：自定义目标姿态（非 default）
):
    robot = env.scene[asset_cfg.name]
    
    if target is None:
        target = robot.data.default_joint_pos
    
    joint_diff = robot.data.joint_pos - target  # [num_envs, num_dof]
    
    # 可选：对关键关节加权（例如腿关节更重要）
    # weights = torch.ones_like(joint_diff)
    # weights[:, [0,1,2,6,7,8]] = 2.0  # 假设这些是髋/膝关节
    
    # 使用缩放后的平方误差（L2 penalty with gain）
    error = torch.sum(torch.square(joint_diff), dim=1)  # scalar per env
    
    # 返回带权重的负惩罚（注意：仍是负值，但可控）
    return -weight * error

# def feet_contact_balance_reward(
#     env: ManagerBasedRLEnv, 
#     sensor_cfg: SceneEntityCfg, 
#     target_contact_count: float = 2.0
# ) -> torch.Tensor:
#     """足部接触平衡奖励函数
    
#     鼓励机器人保持理想的足部接触数量（既不太多也不太少）。
#     对于四足机器人，理想状态是在行走时保持2只脚接触地面以维持平衡。
    
#     参数:
#         env: 强化学习环境实例
#         sensor_cfg: 接触传感器配置信息
#         target_contact_count: 目标接触足部数量，默认为2.0（适用于四足行走）
        
#     返回:
#         奖励值张量，形状为[num_envs]
#     """
#     # 获取接触传感器数据
#     contact_sensor = env.scene.sensors[sensor_cfg.name]
    
#     # 检查哪些足部正在接触地面（接触时间大于0）
#     is_contact = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0
    
#     # 计算每时刻接触地面的足部数量
#     contact_count = torch.sum(is_contact, dim=1).float()
    
#     # 计算与目标接触数量的偏差（使用负的平方误差作为奖励）
#     contact_error = torch.square(contact_count - target_contact_count)
    
#     # 使用指数函数将误差转换为奖励（误差越小奖励越高）
#     reward = torch.exp(-contact_error)
    
#     return reward