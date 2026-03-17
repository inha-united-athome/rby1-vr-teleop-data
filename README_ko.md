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
| `feature/training` | 학습 — openpi Pi05 LoRA 학습 설정, 데이터셋 병합/증강, 정규화 통계 |
| `feature/inference` | 추론 — MuJoCo 시뮬 환경에서 학습된 모델 추론 (joint-space) |
| `feature/dataset` | 데이터셋 — LeRobot v3 형식 원본 + 미러 증강 데이터 (git-lfs) |

---

## Datasets (`feature/dataset` branch)

### Overview

| Dataset | Episodes | Frames | Size | 설명 |
|---------|----------|--------|------|------|
| `door_merged` | 82 | 19,871 | 57M | 문 열기 원본 (실제 로봇 텔레옵) |
| `door_augmented` | 164 | 39,742 | 133M | 문 열기 + L/R 미러 증강 |
| `a0315_merged` | 163 | 20,008 | 222M | 멀티태스크 원본 (4 tasks) |
| `a0315_augmented` | 326 | 40,016 | 413M | 멀티태스크 + L/R 미러 증강 |
| `a0315_drawer_only` | 70 | 14,458 | 56M | 서랍 태스크만 추출 |
| `a0315_drawer_augmented` | 140 | 28,916 | 140M | 서랍 + L/R 미러 증강 |

### Task Composition

**door_merged / door_augmented**
| Task | Episodes | Source |
|------|----------|--------|
| Open the door | 82 | 실제 로봇 텔레옵 |

**a0315_merged / a0315_augmented**
| Task | Episodes | Source |
|------|----------|--------|
| Open the door | 51 | 실제 로봇 텔레옵 |
| Open the drawer | 50 | MuJoCo 시뮬레이션 |
| Pull the dishwasher rack out | 42 | 실제 로봇 텔레옵 |
| Open the middle drawer of the cabinet | 20 | MuJoCo 시뮬레이션 |

**a0315_drawer_only / a0315_drawer_augmented**
| Task | Episodes | Source |
|------|----------|--------|
| Open the drawer | 50 | MuJoCo 시뮬레이션 |
| Open the middle drawer of the cabinet | 20 | MuJoCo 시뮬레이션 |

### Data Format

LeRobot v3 형식 (parquet + MP4 video):

```
dataset/
├── data/chunk-000/file-000.parquet    # state, action, episode_index, frame_index
├── meta/
│   ├── info.json                      # 메타 정보
│   ├── tasks.parquet                  # 태스크 목록
│   └── episodes/chunk-000/*.parquet   # 에피소드 메타
├── videos/
│   ├── observation.images.cam_high/         # head 카메라 (640×480)
│   ├── observation.images.cam_left_wrist/   # 왼쪽 손목 카메라
│   ├── observation.images.cam_right_wrist/  # 오른쪽 손목 카메라
│   ├── observation.images.cam_high_224/     # 224×224 center crop
│   ├── observation.images.cam_left_wrist_224/
│   └── observation.images.cam_right_wrist_224/
└── norm_stats.json                    # 정규화 통계 (mean, std, q01, q99)
```

- **State/Action**: 16-dim `[R_arm(7) | L_arm(7) | R_grip(1) | L_grip(1)]`
- **카메라**: 3대 × 2해상도 (원본 640×480 + 224×224 center crop)
- **그리퍼**: `[0, 1]` 정규화 (0=open, 1=close)

### Mirror Augmentation

`augment_rby1_mirror.py`로 L/R 대칭 증강:
- **State/Action**: R_arm(7) ↔ L_arm(7) 스왑, R_grip ↔ L_grip 스왑, joint 1,2,4,6 부호 반전 (Y/Z축 대칭)
- **Video**: 수평 반전(hflip) + left_wrist ↔ right_wrist 카메라 스왑
- **검증**: `mirror(mirror(x)) == x` (involution) 통과

### Dataset Relationship

```
실제 로봇 텔레옵 데이터   MuJoCo 시뮬 데이터
         │                      │
         ▼                      ▼
    merge_door_datasets.py  merge_datasets_a0315.py  merge_drawer_only.py
         │                      │                         │
         ▼                      ▼                         ▼
    door_merged (82)     a0315_merged (163)     a0315_drawer_only (70)
         │                      │                         │
         ├── augment_rby1_mirror.py ──────────────────────┤
         ▼                      ▼                         ▼
    door_augmented (164) a0315_augmented (326)  a0315_drawer_augmented (140)
```

---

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
