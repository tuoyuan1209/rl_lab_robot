# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def base_yaw_roll(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """获取机器人基座在仿真世界坐标系中的偏航角和滚转角。
    
    该函数用于提取机器人的偏航角(Yaw)和滚转角(Roll)，忽略俯仰角(Pitch)信息。
    这些角度信息对于人形机器人保持平衡和方向控制非常重要。
    
    Args:
        env: 基于管理器的环境实例
        asset_cfg: 场景实体配置，默认为名称为"robot"的实体
        
    Returns:
        torch.Tensor: 包含偏航角和滚转角的张量，形状为(env.num_envs, 2)
    """
    # 提取使用的实体（启用类型提示）
    asset: Articulation = env.scene[asset_cfg.name]
    # 从四元数中提取欧拉角（在世界坐标系中）
    roll, _, yaw = math_utils.euler_xyz_from_quat(asset.data.root_quat_w)
    # 将角度归一化到[-pi, pi]范围内
    roll = torch.atan2(torch.sin(roll), torch.cos(roll))
    yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
    a = torch.cat((yaw.unsqueeze(-1), roll.unsqueeze(-1)), dim=-1)
    if torch.isnan(a).any():
        print("a NaN in observation")
    return a


def base_up_proj(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """计算机器人基座上方朝向向量在世界坐标系上方向量上的投影。
    
    该函数通过计算基座上方向量与世界坐标系上方向量的点积，得到机器人基座相对于重力方向的倾斜程度。
    投影值接近1表示机器人直立，接近0表示机器人水平倒下。
    
    Args:
        env: 基于管理器的环境实例
        asset_cfg: 场景实体配置，默认为名称为"robot"的实体
        
    Returns:
        torch.Tensor: 基座上方向量在世界坐标系Z轴上的投影值，形状为(env.num_envs, 1)
    """
    # 提取使用的实体（启用类型提示）
    asset: Articulation = env.scene[asset_cfg.name]
    # 计算基座上方向量（使用负号因为projected_gravity_b指向重力方向）
    base_up_vec = -asset.data.projected_gravity_b

    b=base_up_vec[:, 2].unsqueeze(-1)
    if torch.isnan(b).any():
        print("b NaN in observation")
    return b


def base_heading_proj(
    env: ManagerBasedEnv, target_pos: tuple[float, float, float], asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """计算机器人基座前向向量在朝向目标方向上的投影。
    
    该函数用于衡量机器人当前朝向与目标方向的一致性。投影值接近1表示机器人正面朝向目标，
    投影值接近-1表示机器人背对目标，投影值接近0表示机器人侧面朝向目标。
    
    Args:
        env: 基于管理器的环境实例
        target_pos: 目标位置坐标 (x, y, z)
        asset_cfg: 场景实体配置，默认为名称为"robot"的实体
        
    Returns:
        torch.Tensor: 基座前向向量在到目标方向上的投影值，形状为(env.num_envs, 1)
    """
    # 提取使用的实体（启用类型提示）
    asset: Articulation = env.scene[asset_cfg.name]
    # 计算到目标位置的向量
    to_target_pos = torch.tensor(target_pos, device=env.device) - asset.data.root_pos_w[:, :3]
    # 忽略Z轴分量，只考虑水平面上的方向
    to_target_pos[:, 2] = 0.0
    # 归一化到目标方向向量
    to_target_dir = math_utils.normalize(to_target_pos)
    # 计算基座前向向量（将本地坐标系的前向向量转换到世界坐标系）
    heading_vec = math_utils.quat_apply(asset.data.root_quat_w, asset.data.FORWARD_VEC_B)
    # 计算前向向量与目标方向向量的点积（投影）
    heading_proj = torch.bmm(heading_vec.view(env.num_envs, 1, 3), to_target_dir.view(env.num_envs, 3, 1))

    c=heading_proj.view(env.num_envs, 1)
    if torch.isnan(c).any():
        print("c NaN in observation")
    return c


def base_angle_to_target(
    env: ManagerBasedEnv, target_pos: tuple[float, float, float], asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """计算机器人基座前向向量与指向目标向量之间的夹角。
    
    该函数计算机器人当前朝向与目标方向之间的夹角，用于指导机器人转向目标。
    角度为正表示需要向左转，角度为负表示需要向右转。
    
    Args:
        env: 基于管理器的环境实例
        target_pos: 目标位置坐标 (x, y, z)
        asset_cfg: 场景实体配置，默认为名称为"robot"的实体
        
    Returns:
        torch.Tensor: 基座前向向量与到目标向量之间的夹角，形状为(env.num_envs, 1)
                    角度范围在[-pi, pi]之间
    """
    # 提取使用的实体（启用类型提示）
    asset: Articulation = env.scene[asset_cfg.name]
    # 计算到目标位置的向量
    to_target_pos = torch.tensor(target_pos, device=env.device) - asset.data.root_pos_w[:, :3]
    # 计算到目标的角度（atan2(y, x)给出从X轴正方向到点(x,y)的角度）
    walk_target_angle = torch.atan2(to_target_pos[:, 1], to_target_pos[:, 0])
    # 从四元数中提取基座偏航角
    _, _, yaw = math_utils.euler_xyz_from_quat(asset.data.root_quat_w)
    # 计算到目标的角度与当前偏航角的差值，并归一化到[-pi, pi]范围
    angle_to_target = walk_target_angle - yaw
    angle_to_target = torch.atan2(torch.sin(angle_to_target), torch.cos(angle_to_target))
    d=angle_to_target.unsqueeze(-1)
    if torch.isnan(d).any():
        print("d NaN in observation")
    return d
