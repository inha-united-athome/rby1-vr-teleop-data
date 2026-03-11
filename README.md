# RBY1 VR Teleoperation & Data Collection

RBY1 로봇의 VR 텔레오퍼레이션 + MuJoCo 시뮬레이션 + LeRobot 형식 데이터 수집 통합 패키지.

## Structure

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
