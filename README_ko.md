[English](README.md) | 한국어

# RBY1 VR Teleoperation & Data Collection

RBY1 로봇의 VR 텔레오퍼레이션 + MuJoCo 시뮬레이션 + LeRobot 형식 데이터 수집 통합 패키지.

### Real Robot Data Collection (Open the Door)
![Real Robot Data Collection](assets/images/real_data_collection.png)

### MuJoCo Sim Data Collection (Drawer Pull)
![Sim Data Collection](assets/images/sim_data_collection.png)

## Branches

| Branch | 설명 |
|--------|------|
| `main` | 데이터 취득 — VR 텔레옵, 시뮬 녹화, 실제 로봇 레코딩 |
| `feature/training` | 학습 — openpi Pi05 LoRA 학습 설정, 데이터셋 병합, 정규화 통계 |
| `feature/inference` | 추론 — MuJoCo 시뮬 환경에서 학습된 모델 추론 (joint-space) |
| `feature/dataset` | 데이터셋 — LeRobot v3 형식 원본 + 미러 증강 데이터 (git-lfs) |

## Structure (main)

```
├── record_rby1_standalone.py   # 실제 로봇 LeRobot 데이터 레코더 (마스터암 텔레옵)
├── robot.xml                   # VLA 추론용 로봇 MuJoCo 모델 (카메라 수정 포함)
├── integration/                # VR ↔ MuJoCo 시뮬 브릿지
│   ├── sim_vr_teleop.py        # VR 컨트롤러 → Jacobian IK → ROS2 퍼블리시
│   ├── sim_recorder.py         # 시뮬 데이터 LeRobot v3 형식 녹화
│   └── config.py               # 설정 파일
└── mujoco_sim/                 # MuJoCo 시뮬레이션 (rby1-mujoco-ros2 수정본)
    ├── run_simul.sh            # 시뮬 시작 스크립트
    ├── scripts/
    │   └── sim_launch.py       # MuJoCo 시뮬 + ROS2 (중력보상 임피던스 제어)
    └── models/mujoco/          # MuJoCo XML + 메시 에셋
        ├── home_rby1.xml       # 메인 씬 (홈 환경)
        ├── model_act.xml       # 액추에이터 정의 (motor 임피던스)
        ├── rby1_v1.1_sensors.xml  # 로봇 모델 + 센서 + 카메라
        └── obj_assets/         # YCB 물체 + 가구 메시
```

## Key Features

### MuJoCo Simulation
- **중력보상 임피던스 제어**: 실제 로봇 firmware와 동일한 `τ = gravity_comp + kp*(target-q) - kv*qdot`
- **물리 현실성**: Newton solver, elliptic cone, noslip, YCB collision meshes
- **카메라 3대**: head_cam, right_hand_cam, left_hand_cam (실제 RealSense 배치 매칭)

### VR Teleoperation
- Meta Quest VR 컨트롤러 → Jacobian IK → 시뮬 로봇 제어
- 1:1 스케일 매핑, 그리퍼 트리거 제어
- ROS2 기반 통신

### Data Collection
- **실제 로봇**: `record_rby1_standalone.py` (마스터암 텔레옵, RealSense 카메라)
- **시뮬레이션**: `sim_recorder.py` (MuJoCo 렌더링 카메라)
- LeRobot v3 형식 (parquet + video)

## 설치

```bash
git clone https://github.com/inha-united-athome/rby1-vr-teleop-data.git
cd rby1-vr-teleop-data

# rclpy · cv_bridge · tf2_ros 는 ROS 2 Humble 에서 제공
source /opt/ros/humble/setup.bash
pip install mujoco==3.5.0 rby1-sdk lerobot hydra-core scipy opencv-python pyarrow pynput
```

VR 텔레옵은 PC 와 같은 네트워크의 Meta Quest 가 필요합니다 (`run_simul.sh --local_ip <PC IP> --quest_ip <Quest IP>`).

## Quick Start

### MuJoCo Simulation + VR
```bash
# 시뮬 시작
cd mujoco_sim
bash run_simul.sh --teleop vr --envs home

# VR 텔레옵 (별도 터미널)
cd integration
python sim_vr_teleop.py

# 데이터 녹화 (별도 터미널)
cd integration
python sim_recorder.py --task "pick up the apple"
```

### Real Robot Recording
```bash
python record_rby1_standalone.py \
    --address 192.168.30.1:50051 \
    --teleop \
    --mode impedance \
    --episodes 10 \
    --task "pick up the red block"
```

## Dependencies
- MuJoCo 3.5.0
- ROS2 Humble
- Python 3.10
- rby1-sdk
- lerobot

## Data Format

LeRobot v3 형식 (parquet + MP4 video):
- **State/Action**: 16-dim `[right_arm(7) + right_grip(1) + left_arm(7) + left_grip(1)]`
- **카메라**: `cam_high` (head), `cam_left_wrist`, `cam_right_wrist` — 640×480 → 224×224 center crop
- **그리퍼**: [0, 1] 정규화 (0=open, 1=close)

> ⚠ **그리퍼 토크 변환**: sim_recorder.py는 MuJoCo 그리퍼 토크를 [0,1]로 변환합니다.
> `R_close = (50 - R_torque) / 150`, `L_close = (L_torque + 50) / 150`

## 라이선스
이 저장소의 코드는 [Apache License 2.0](LICENSE) 으로 공개합니다.
`mujoco_sim/models/` 의 로봇 · 물체 모델은 [rby1-sdk](https://github.com/RainbowRobotics/rby1-sdk) (Apache-2.0), [rby1-mujoco-ros2](https://github.com/inha-united-athome/rby1-mujoco-ros2), [YCB object set](https://www.ycbbenchmarks.com/) 에서 가져왔으며 원래 라이선스를 따릅니다.
