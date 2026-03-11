"""
통합 설정 모듈 — 5개 서브시스템 간 매핑 및 파라미터 관리.

시스템 구성:
  - DexGarmentLab : Isaac Sim garment manipulation (UR10e + Shadow Hand, 60 DOF)
  - rby1-isaacsim-ros2 : RBY1 robot Isaac Sim + ROS2 bridge (24 DOF + grippers)
  - openpi : Policy inference server (WebSocket, LIBERO/ALOHA format)
  - RBY1_Teleoperation_Core : Meta Quest VR teleoperation
  - rby1-sdk : Robot control SDK (gRPC, 500Hz)
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import numpy as np


class OperationMode(Enum):
    """운영 모드."""
    VR_TELEOP = "vr_teleop"              # VR 원격조작 → 로봇 직접 제어
    VR_DATA_COLLECTION = "vr_data_collect"  # VR 원격조작 → 데이터 수집
    POLICY_INFERENCE = "policy_inference"    # OpenPI 정책 추론 → 로봇 제어
    POLICY_VALIDATION = "policy_validation" # OpenPI 정책 검증 (자동)


class TargetRobot(Enum):
    """대상 로봇."""
    RBY1_SIM = "rby1_sim"        # Isaac Sim 내 RBY1
    RBY1_REAL = "rby1_real"      # 실물 RBY1
    UR10E_SIM = "ur10e_sim"      # DexGarmentLab 기본 UR10e (테스트용)


@dataclass
class NetworkConfig:
    """네트워크 통신 설정."""
    # OpenPI 정책 서버
    openpi_host: str = "0.0.0.0"
    openpi_port: int = 8000

    # VR 원격조작
    vr_udp_port: int = 5005
    vr_zmq_port: int = 5555
    vr_zmq_address: str = "tcp://localhost:5555"

    # RBY1 SDK (gRPC)
    rby1_address: str = "192.168.30.1:50051"
    rby1_model: str = "a"  # "a" (24DOF), "m" (26DOF), "ub" (18DOF)

    # ROS2 topics (rby1-isaacsim-ros2)
    ros2_joint_states_topic: str = "/joint_states"
    ros2_joint_commands_topic: str = "/joint_commands"
    ros2_rgb_topic: str = "/rgb"
    ros2_cmd_vel_topic: str = "/cmd_vel"


@dataclass
class CameraConfig:
    """카메라 설정."""
    # DexGarmentLab 환경 카메라
    env_camera_position: list = field(default_factory=lambda: [0.0, 5.0, 8.0])
    env_camera_orientation: list = field(default_factory=lambda: [0.0, 60.0, -90.0])
    env_camera_resolution: tuple = (640, 480)

    # OpenPI 입력 이미지 크기
    policy_image_size: tuple = (224, 224)

    # 손목 카메라 (RBY1 EE에 장착)
    wrist_camera_enabled: bool = True
    wrist_camera_resolution: tuple = (640, 480)


# ── RBY1 로봇 사양 ──────────────────────────────────

@dataclass
class RBY1Spec:
    """RBY1-A 로봇 DOF 구조."""
    # 전체 24 DOF (모델 A 기준)
    mobility_dof: int = 2     # right_wheel, left_wheel
    torso_dof: int = 6        # torso_0 ~ torso_5
    right_arm_dof: int = 7    # right_arm_0 ~ right_arm_6
    left_arm_dof: int = 7     # left_arm_0 ~ left_arm_6
    head_dof: int = 2         # head_0, head_1

    @property
    def total_dof(self) -> int:
        return (self.mobility_dof + self.torso_dof +
                self.right_arm_dof + self.left_arm_dof + self.head_dof)

    # 초기 자세 (팔 테이블탑 작업용)
    right_arm_init: np.ndarray = field(default_factory=lambda: np.array(
        [-0.35, -0.60, -1.10, -1.00, -3.00, -1.74, -2.00]))
    left_arm_init: np.ndarray = field(default_factory=lambda: np.array(
        [-0.35, 0.60, 1.10, -1.00, 3.00, -1.74, 2.00]))
    torso_init: np.ndarray = field(default_factory=lambda: np.zeros(6))

    # 조인트 인덱스 매핑 (24-DOF 벡터 내 슬라이스)
    @property
    def mobility_slice(self) -> slice:
        return slice(0, 2)

    @property
    def torso_slice(self) -> slice:
        return slice(2, 8)

    @property
    def right_arm_slice(self) -> slice:
        return slice(8, 15)

    @property
    def left_arm_slice(self) -> slice:
        return slice(15, 22)

    @property
    def head_slice(self) -> slice:
        return slice(22, 24)


# ── 좌표계 변환 ──────────────────────────────────

# VR(Unity) → RBY1 로봇 좌표 변환 (rby1-examples-vr-teleop 참조)
T_VR_TO_ROBOT = np.array([
    [0, -1, 0, 0],
    [0,  0, 1, 0],
    [1,  0, 0, 0],
    [0,  0, 0, 1],
], dtype=np.float64)

# DexGarmentLab → RBY1 좌표 변환 (필요 시 조정)
T_DEXGARMENT_TO_RBY1 = np.eye(4, dtype=np.float64)


# ── OpenPI 정책 관측 포맷 ──────────────────────────

@dataclass
class PolicyObsFormat:
    """OpenPI에 전달할 관측 데이터 포맷 정의."""

    # LIBERO 형식 (단일 팔, 7D 행동)
    # observation/state: [eef_pos(3), eef_axisangle(3), gripper_qpos(2)] = 8D
    # observation/image: (224, 224, 3) uint8
    # observation/wrist_image: (224, 224, 3) uint8
    # prompt: str
    state_dim: int = 8
    action_dim: int = 7  # [delta_pos(3), delta_ori(3), gripper(1)]

    # ALOHA 형식 (양팔, 14D 상태)
    # state: [left_arm(6), left_grip(1), right_arm(6), right_grip(1)] = 14D
    # images: {cam_high, cam_low, cam_left_wrist, cam_right_wrist}
    bimanual_state_dim: int = 16  # RBY1 bimanual: [joints(14), grip_r, grip_l]
    bimanual_action_dim: int = 16

    image_rotate_180: bool = True       # agentview 180도 회전 (LIBERO 학습 관례)
    wrist_rotate_90cw: bool = True      # 손목 이미지 90도 시계방향 회전


@dataclass
class IntegrationConfig:
    """통합 전체 설정."""
    mode: OperationMode = OperationMode.VR_TELEOP
    target: TargetRobot = TargetRobot.RBY1_SIM
    network: NetworkConfig = field(default_factory=NetworkConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    robot: RBY1Spec = field(default_factory=RBY1Spec)
    policy_obs: PolicyObsFormat = field(default_factory=PolicyObsFormat)

    # 운영 파라미터
    control_hz: float = 50.0        # 제어 루프 주파수
    policy_replan_steps: int = 5    # 정책 재추론 간격 (스텝 수)
    action_horizon: int = 10        # 행동 청크 크기
    max_episode_steps: int = 1000
    headless: bool = False          # Isaac Sim headless 모드

    # 작업 설명 (정책 프롬프트)
    task_prompt: str = "pick up the garment"

    # 데이터 저장 경로
    data_save_dir: str = "Data/integrated_collection"
