# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""人形机器人环境配置文件

该文件定义了一个人形机器人行走任务的完整环境配置，包括场景设置、动作空间、观测空间、奖励函数、
终止条件等所有强化学习环境所需的关键组件。

这是一个基于ManagerBasedRLEnv的环境配置，使用了模块化的设计方法来组织各个组件。
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass

# 导入自定义的MDP函数（包括动作、观测、奖励等相关函数）
import isaaclab_tasks.manager_based.classic.humanoid.mdp as mdp

# 导入预定义的人形机器人资产配置
#from isaaclab_assets.robots.humanoid import HUMANOID_CFG  # isort:skip
from isaaclab_assets.robots.unitree import G1_CFG

##
# 场景定义
##


@configclass
class MySceneCfg(InteractiveSceneCfg):
    """地形场景配置，包含一个人形机器人
    
    定义了仿真的基本场景元素，包括地面、机器人和光源。
    """

    # 地面地形配置
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",              # 地面在场景中的路径
        terrain_type="plane",                   # 地形类型为平面
        collision_group=-1,                     # 碰撞组设置
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=1.0,               # 静摩擦系数
            dynamic_friction=1.0,              # 动摩擦系数
            restitution=0.0                    # 恢复系数（弹性）
        ),
        debug_vis=False,                        # 是否显示调试可视化
    )

    # 机器人配置，使用宇树G1机器人配置并替换其路径
    robot = G1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


    # 光源配置
    light = AssetBaseCfg(
        prim_path="/World/light",               # 光源在场景中的路径
        spawn=sim_utils.DistantLightCfg(
            color=(0.75, 0.75, 0.75),          # 光源颜色(RGB)
            intensity=3000.0                   # 光照强度
        ),
    )


##
# MDP设置（马尔可夫决策过程）
##


@configclass
class ActionsCfg:
    """MDP的动作规格定义
    
    定义了强化学习环境中的动作空间，这里是关节力矩控制。
    """

    # 关节力矩动作配置（适配宇树G1机器人）
    joint_effort = mdp.JointEffortActionCfg(
        asset_name="robot",                     # 控制的目标资产名称
        joint_names=[".*"],                     # 控制所有关节（正则表达式匹配所有）
        scale={                                 # 各关节力矩缩放因子
            ".*_hip_yaw_joint": 150.0,         # 髋关节偏航
            ".*_hip_roll_joint": 150.0,        # 髋关节翻滚
            ".*_hip_pitch_joint": 200.0,       # 髋关节俯仰
            ".*_knee_joint": 200.0,            # 膝关节
            ".*_ankle_pitch_joint": 20.0,      # 踝关节俯仰
            ".*_ankle_roll_joint": 20.0,       # 踝关节翻滚
            "torso_joint": 200.0,              # 躯干关节
            ".*_shoulder_pitch_joint": 40.0,   # 肩关节俯仰
            ".*_shoulder_roll_joint": 40.0,    # 肩关节翻滚
            ".*_shoulder_yaw_joint": 40.0,     # 肩关节偏航
            ".*_elbow_pitch_joint": 40.0,      # 肘关节俯仰
            ".*_elbow_roll_joint": 40.0,       # 肘关节翻滚
            # 手部关节
            ".*_five_joint": 10.0,
            ".*_three_joint": 10.0,
            ".*_six_joint": 10.0,
            ".*_four_joint": 10.0,
            ".*_zero_joint": 10.0,
            ".*_one_joint": 10.0,
            ".*_two_joint": 10.0,
        },
    )

@configclass
class ObservationsCfg:
    """MDP的观测规格定义
    
    定义了强化学习环境中的观测空间，即智能体能够感知的状态信息。
    """

    @configclass
    class PolicyCfg(ObsGroup):
        """策略网络所需的观测信息组
        
        包含了策略网络做出决策所需的所有观测信息。
        """

        # 机器人基座高度（Z坐标）
        base_height = ObsTerm(func=mdp.base_pos_z)
        # 基座线速度
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        # 基座角速度（缩放因子0.25用于归一化）
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.25)
        # 基座偏航角和滚转角
        base_yaw_roll = ObsTerm(func=mdp.base_yaw_roll)
        # 基座朝向目标的角度
        # base_angle_to_target = ObsTerm(
        #     func=mdp.base_angle_to_target, 
        #     params={"target_pos": (1000.0, 0.0, 0.0)}  # 目标位置设置在X轴正方向远处
        # )
        # 基座上方向量在世界Z轴上的投影
        base_up_proj = ObsTerm(func=mdp.base_up_proj)
        # 基座前向向量在朝向目标方向上的投影
        # base_heading_proj = ObsTerm(
        #     func=mdp.base_heading_proj, 
        #     params={"target_pos": (1000.0, 0.0, 0.0)}  # 目标位置设置在X轴正方向远处
        # )
        # 关节位置归一化值（相对于关节限制范围）
        joint_pos_norm = ObsTerm(func=mdp.joint_pos_limit_normalized)
        # 关节相对速度（缩放因子0.1用于归一化）
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.1)
        # 脚部受到的外力（缩放因子0.01用于归一化）
        # feet_body_forces = ObsTerm(
        #     func=mdp.body_incoming_wrench,
        #     scale=0.01,
        #     params={
        #         "asset_cfg": SceneEntityCfg(
        #             "robot", 
        #             body_names=["left_ankle_link", "right_ankle_link"]  # G1机器人的脚部链接名称
        #         )
        #     },
        # )
        # 上一时刻的动作值
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            """后初始化处理"""
            self.enable_corruption = False      # 禁用观测噪声
            self.concatenate_terms = True       # 启用观测项连接（将所有观测项连接成一个向量）

    # 观测组定义
    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """事件配置
    
    定义了在环境中定期或在特定条件下触发的事件，如重置时的状态初始化。
    """

    # 重置机器人基座状态的事件
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,     # 使用均匀分布重置根状态的函数
        mode="reset",                          # 触发模式：重置时触发
        params={
            "pose_range": {},                  # 位姿范围（空字典表示使用默认值）
            "velocity_range": {}               # 速度范围（空字典表示使用默认值）
        },
    )

    # 重置机器人关节状态的事件
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,       # 通过偏移量重置关节的函数
        mode="reset",                          # 触发模式：重置时触发
        params={
            "position_range": (-0.1, 0.1),     # 关节位置随机偏移范围（弧度）
            "velocity_range": (-0.1, 0.1),     # 关节速度随机偏移范围（弧度/秒）
        },
    )


@configclass
class RewardsCfg:
    """MDP的奖励项定义
    
    定义了强化学习环境中的奖励函数，用于引导智能体学习期望的行为。
    每个奖励项都有权重参数，正数表示奖励，负数表示惩罚。
    """

    # # (1) 前进进度奖励：鼓励机器人向目标前进
    # progress = RewTerm(
    #     func=mdp.progress_reward,              # 进度奖励函数
    #     weight=1.0,                            # 奖励权重
    #     params={"target_pos": (1000.0, 0.0, 0.0)}  # 目标位置
    # )
    # # (2) 存活奖励：鼓励机器人保持运行状态
    # alive = RewTerm(func=mdp.is_alive, weight=2.0)
    # # (3) 直立姿态奖励：鼓励机器人保持直立
    # upright = RewTerm(
    #     func=mdp.upright_posture_bonus,        # 直立姿态奖励函数
    #     weight=0.1,                            # 奖励权重较小
    #     params={"threshold": 0.93}             # 直立阈值
    # )
    # # (4) 朝向目标奖励：鼓励机器人面向目标方向
    # move_to_target = RewTerm(
    #     func=mdp.move_to_target_bonus,         # 朝向目标奖励函数
    #     weight=0.5,                            # 奖励权重
    #     params={
    #         "threshold": 0.8,                  # 朝向阈值
    #         "target_pos": (1000.0, 0.0, 0.0)   # 目标位置
    #     }
    # )
    # (5) 动作大小惩罚：避免过大的控制命令
    action_l2 = RewTerm(func=mdp.action_l2, weight=-0.01)
    # (6) 能量消耗惩罚：鼓励节能行为
    energy = RewTerm(
        func=mdp.power_consumption,            # 功率消耗惩罚函数
        weight=-0.005,                         # 惩罚权重（负值）
        params={
            "gear_ratio": {                    # 各关节齿轮比（与动作配置中一致）
                ".*_hip_yaw_joint": 150.0,     # 髋关节偏航
                ".*_hip_roll_joint": 150.0,    # 髋关节翻滚
                ".*_hip_pitch_joint": 200.0,   # 髋关节俯仰
                ".*_knee_joint": 200.0,        # 膝关节
                ".*_ankle_pitch_joint": 20.0,  # 踝关节俯仰
                ".*_ankle_roll_joint": 20.0,   # 踝关节翻滚
                "torso_joint": 200.0,          # 躯干关节
                ".*_shoulder_pitch_joint": 40.0,  # 肩关节俯仰
                ".*_shoulder_roll_joint": 40.0,   # 肩关节翻滚
                ".*_shoulder_yaw_joint": 40.0,    # 肩关节偏航
                ".*_elbow_pitch_joint": 40.0,     # 肘关节俯仰
                ".*_elbow_roll_joint": 40.0,      # 肘关节翻滚
                # 手部关节
                ".*_five_joint": 10.0,
                ".*_three_joint": 10.0,
                ".*_six_joint": 10.0,
                ".*_four_joint": 10.0,
                ".*_zero_joint": 10.0,
                ".*_one_joint": 10.0,
                ".*_two_joint": 10.0,
            }
        },
    )
    # (7) 关节极限位置惩罚：避免关节接近运动范围极限
    joint_pos_limits = RewTerm(
        func=mdp.joint_pos_limits_penalty_ratio,  # 关节位置限制惩罚函数
        weight=-0.5,                          # 惩罚权重
        params={
            "threshold": 0.98,                 # 关节极限阈值（98%的关节范围）
            "gear_ratio": {                    # 各关节齿轮比
                ".*_hip_yaw_joint": 150.0,     # 髋关节偏航
                ".*_hip_roll_joint": 150.0,    # 髋关节翻滚
                ".*_hip_pitch_joint": 200.0,   # 髋关节俯仰
                ".*_knee_joint": 200.0,        # 膝关节
                ".*_ankle_pitch_joint": 20.0,  # 踝关节俯仰
                ".*_ankle_roll_joint": 20.0,   # 踝关节翻滚
                "torso_joint": 200.0,          # 躯干关节
                ".*_shoulder_pitch_joint": 40.0,  # 肩关节俯仰
                ".*_shoulder_roll_joint": 40.0,   # 肩关节翻滚
                ".*_shoulder_yaw_joint": 40.0,    # 肩关节偏航
                ".*_elbow_pitch_joint": 40.0,     # 肘关节俯仰
                ".*_elbow_roll_joint": 40.0,      # 肘关节翻滚
                # 手部关节
                ".*_five_joint": 10.0,
                ".*_three_joint": 10.0,
                ".*_six_joint": 10.0,
                ".*_four_joint": 10.0,
                ".*_zero_joint": 10.0,
                ".*_one_joint": 10.0,
                ".*_two_joint": 10.0,
            },
        },
    )
    # ---- COM 高度稳定（防止蹲下或跳起）----
    # com_height_stability = RewTerm(
    #     func=mdp.com_height_error,
    #     weight=1.0,
    #     params={
    #         "target_height": 1.34,  # 设为机器人站立时 COM 的正常高度
    #         "asset_cfg": SceneEntityCfg("robot"),
    #     },
    # )

    # ---- 线速度平稳（避免漂移）----
    lin_vel_stability = RewTerm(
        func=mdp.base_lin_vel_error,
        weight=0.2,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )

    # ---- 角速度平稳（避免身体旋转抖动）----
    ang_vel_stability = RewTerm(
        func=mdp.base_ang_vel_error,
        weight=0.1,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )

    # ---- 关节力矩正则化（防止大力输出）----
    torque_regularization = RewTerm(
        func=mdp.joint_torques_l2_error,
        weight=1e-5,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )

    # ---- 动作变化率（防止抖动 / 平滑动作）----
    action_rate_penalty = RewTerm(
        func=mdp.action_rate_l2_error,
        weight=0.001,
    )

    # 添加存活奖励 - 鼓励智能体保持在有效的状态中
    alive_bonus = RewTerm(
        func=mdp.alive_bonus,
        weight=0.5,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

     # 添加站立奖励
    stand_reward = RewTerm(
        func=mdp.stand_reward,
        weight=2.0,
        params={
            "stand_height": 0.74,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    # 添加关节位置奖励，鼓励保持默认姿势
    # joint_position_reward = RewTerm(
    #     func=mdp.joint_position_reward,
    #     weight=1.0,
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot"),
    #     },
    # )
    # ---- 接触平衡（确保脚接触地面）----
    # feet_balance = RewTerm(
    #     func=mdp.feet_contact_balance_reward,
    #     weight=5.0,
    #     params={
    #         "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["left_foot", "right_foot"]),
    #         "target_contact_count": 2.0,
    #     },
    # )



@configclass
class TerminationsCfg:
    """MDP的终止条件定义
    
    定义了强化学习环境中episode结束的条件。
    """

    # (1) 时间超时终止：达到最大episode长度时终止
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # (2) 跌倒终止：机器人高度过低时终止（认为已经跌倒）
    torso_height = DoneTerm(
        func=mdp.root_height_below_minimum,    # 根据根节点高度判断是否跌倒
        params={"minimum_height": 0.5}         # 最小高度阈值
    )


@configclass
class HumanoidEnvCfg(ManagerBasedRLEnvCfg):
    """MuJoCo风格人形机器人行走环境的完整配置
    
    这是整个环境的主配置类，整合了场景、观测、动作、奖励、终止条件等所有设置。
    """

    # 场景设置：使用自定义场景配置，包含4096个并行环境，环境间距5米
    #scene: MySceneCfg = MySceneCfg(num_envs=16, env_spacing=5.0, clone_in_fabric=True)
    scene: MySceneCfg = MySceneCfg(num_envs=2048, env_spacing=5.0, clone_in_fabric=True)
    # 基本设置
    observations: ObservationsCfg = ObservationsCfg()  # 观测配置
    actions: ActionsCfg = ActionsCfg()                # 动作配置
    # MDP设置
    rewards: RewardsCfg = RewardsCfg()                # 奖励配置
    terminations: TerminationsCfg = TerminationsCfg() # 终止条件配置
    events: EventCfg = EventCfg()                     # 事件配置

    def __post_init__(self):
        """后初始化处理，设置环境的基本参数"""
        # 通用设置
        self.decimation = 4                           # 决策频率降采样因子（物理步数:控制步数 = 4:1）
        self.episode_length_s = 20.0                  # episode长度（秒）
        # 仿真设置
        self.sim.dt = 1 / 120.0                       # 物理仿真时间步长（120Hz）
        self.sim.render_interval = self.decimation    # 渲染间隔
        self.sim.physx.bounce_threshold_velocity = 0.2  # PhysX反弹速度阈值
        # 优化内存使用的PhysX参数
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 1024 * 1024 * 1  # 从4减少到1
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 1024 * 1024 * 4      # 从32减少到4
        self.sim.physx.gpu_max_rigid_contact_count = 1024 * 1024 * 1             # 添加限制
        self.sim.physx.gpu_max_rigid_patch_count = 1024 * 1024 * 1               # 添加限制
        self.sim.physx.gpu_heap_capacity = 64 * 1024 * 1024                      # 减少GPU堆容量
        # 默认摩擦材料属性
        self.sim.physics_material.static_friction = 1.0   # 静摩擦系数
        self.sim.physics_material.dynamic_friction = 1.0  # 动摩擦系数
        self.sim.physics_material.restitution = 0.0       # 恢复系数