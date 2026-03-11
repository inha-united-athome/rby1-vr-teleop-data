# 시뮬레이션 VR 원격조작 통합 가이드

## 개요

Meta Quest VR 헤드셋으로 시뮬레이션 속 RBY1 로봇을 원격조작하는 방법.
실물 로봇 없이 Isaac Sim 또는 MuJoCo 시뮬레이터에서 동작.

```
┌─────────────────┐     UDP (5005)     ┌────────────────────┐
│  Meta Quest VR  │ ─────────────────→ │  sim_vr_teleop.py  │
│  (HMD+컨트롤러) │                    │  (이 패키지)        │
└─────────────────┘                    └──────┬─────────────┘
                                              │  ROS2 Topics
                      ┌───────────────────────┼───────────────────────┐
                      │ /joint_commands        │ /cmd_vel              │
                      ▼                        ▼                      │
        ┌──────────────────────────┐                                  │
        │  시뮬레이터 (택 1)        │                                  │
        │  ■ Isaac Sim + ROS2      │◄─────────────────────────────────┘
        │  ■ MuJoCo + ROS2        │
        └──────────┬───────────────┘
                   │ /joint_states, /rgb
                   ▼
        ┌──────────────────────────┐
        │  sim_vr_teleop.py        │─── ZMQ PUB (5555) ──→ [데이터 수집]
        │  (FK + 자코비안 IK)       │
        └──────────────────────────┘
```

---

## 경로 A: MuJoCo 시뮬 (간편 — GPU 불필요)

### 1. 사전 설치

```bash
# MuJoCo 3.3.7
wget https://github.com/google-deepmind/mujoco/releases/download/3.3.7/mujoco-3.3.7-linux-x86_64.tar.gz
tar -xvzf mujoco-3.3.7-linux-x86_64.tar.gz
echo 'export MUJOCO_GL=egl MUJOCO_DIR=$HOME/mujoco-3.3.7 LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$HOME/mujoco-3.3.7/bin' >> ~/.bashrc
source ~/.bashrc

# Python 패키지
pip install mujoco hydra-core numpy scipy pyzmq
sudo apt install -y python3-pynput

# ROS2 Humble (이미 설치된 경우 스킵)
source /opt/ros/humble/setup.bash

# rby1-sdk (오프라인 FK/자코비안용)
cd rby1-sdk && pip install -e . && cd ..
```

### 2. 시뮬레이터 실행

```bash
# 터미널 1 — MuJoCo 시뮬레이터 + ROS2
cd rby1-mujoco-ros2
bash run_simul.sh --teleop false --envs base
```

### 3. VR 원격조작 실행

```bash
# 터미널 2 — VR 브리지 (Meta Quest 연결)
cd integration
python3 sim_vr_teleop.py \
    --local_ip <이_PC의_IP> \
    --meta_quest_ip <Meta_Quest_IP>

# Meta Quest 없이 테스트 (더미 모드):
python3 sim_vr_teleop.py --dummy
```

### 4. (선택) 키보드 텔레오퍼레이션

MuJoCo는 키보드 텔레오퍼레이션도 내장:
```bash
cd rby1-mujoco-ros2
bash run_simul.sh --teleop true --envs base
# R: 레디 포즈, W/A/X/D/S: 이동, Q: 종료
```

---

## 경로 B: Isaac Sim + ROS2 (고품질 렌더링)

### 1. 사전 설치

```bash
# Isaac Sim 5.1.0 (공식 문서 참고)
# https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/download.html

# RBY1 USD 모델 다운로드
# https://drive.google.com/drive/folders/1FwdrhaHXlAxxRLxPmeWcErxue1Za8a3X

# ROS2 Humble + MoveIt2
source /opt/ros/humble/setup.bash

# Python 패키지
pip install numpy scipy pyzmq

# rby1-sdk
cd rby1-sdk && pip install -e . && cd ..
```

### 2. Isaac Sim 실행

```bash
# 터미널 1 — Isaac Sim (ROS2 브리지 포함)
# Isaac Sim에서 다운로드한 USD 파일을 열기
# File > Open > rby1_isaac.usd
# 그 후 Play 클릭
```

### 3. MoveIt2 실행 (선택)

```bash
# 터미널 2 — MoveIt2 (Cartesian 제어가 필요한 경우)
cd rby1-isaacsim-ros2
ros2 launch rby1_isaac_moveit_config demo.launch.py
```

### 4. VR 원격조작 실행

```bash
# 터미널 3 — VR 브리지
cd integration
python3 sim_vr_teleop.py \
    --local_ip <이_PC의_IP> \
    --meta_quest_ip <Meta_Quest_IP>
```

---

## Meta Quest 설정

### VR 준비

1. Meta Quest를 **개발자 모드**로 전환
   - [Meta Developer 사이트](https://developer.oculus.com/manage/organizations/) 조직 생성
   - 스마트폰 Meta Quest 앱 > 기기 > 개발자 모드 켜기

2. Unity 앱 빌드 및 설치 (rby1-examples-vr-teleop 사용)
   - Unity 6000.1.0f1, Android Build Support
   - XR Plug-in Management, Oculus XR Plugin, XR Interaction Toolkit, Newtonsoft Json 설치
   - `RBY1_Teleoperation_Core/` 프로젝트를 Unity에서 열기
   - Build and Run → Meta Quest에 APK 배포

3. **PC와 Meta Quest가 같은 Wi-Fi** 에 연결 확인

### 컨트롤러 조작법

| 입력 | 동작 |
|------|------|
| **오른쪽 A 버튼** | 레디 포즈로 이동 + 텔레오퍼레이션 시작 |
| **오른쪽 B 버튼** | 텔레오퍼레이션 정지 |
| **오른쪽 Grip** (꽉 쥐기) | 오른팔 클러칭 ON (놓으면 OFF) |
| **왼쪽 Grip** (꽉 쥐기) | 왼팔 클러칭 ON |
| **오른쪽 Trigger** | 오른쪽 그리퍼 제어 |
| **왼쪽 Trigger** | 왼쪽 그리퍼 제어 |
| **오른쪽 썸스틱** | 모바일 베이스 이동 |
| **왼쪽 썸스틱** | 모바일 베이스 회전 |

> **클러칭**: Grip 버튼을 꽉 쥐면 VR 컨트롤러 움직임이 로봇 팔에 반영됨.
> 놓으면 로봇 팔이 마지막 위치에서 정지 (실수 방지 메커니즘).

---

## 고급: OpenPI 정책 추론 + 시뮬 연동

VR 원격조작이 아닌 학습된 정책으로 로봇을 제어할 경우:

```bash
# 터미널 1 — 시뮬레이터 (위의 경로 A 또는 B)

# 터미널 2 — OpenPI 정책 서버
cd openpi
python scripts/serve_policy.py pi05_libero --port 8000

# 터미널 3 — 정책 실행
cd integration
python3 -m integration.run --mode policy_inference --target rby1_sim \
    --openpi-host localhost --openpi-port 8000 \
    --prompt "fold the shirt"
```

---

## 고급: VR 데이터 수집

시뮬에서 VR 원격조작 + 데이터 녹화:

```bash
# 터미널 1 — 시뮬레이터

# 터미널 2 — sim_vr_teleop.py 실행 (위와 동일)

# 터미널 3 — 데이터 수집 (ZMQ SUB으로 VR 상태 구독)
cd integration
python3 -m integration.run --mode vr_data_collect --target rby1_sim \
    --save-dir ../Data/sim_teleop
```

---

## 파일 구조

```
integration/
├── sim_vr_teleop.py            ★ 시뮬 VR 원격조작 브리지 (핵심)
├── config.py                   # 통합 설정 (네트워크, 로봇, 카메라)
├── observation_adapter.py      # 관측 변환 (RBY1/DexGarment → OpenPI)
├── action_adapter.py           # 행동 변환 (OpenPI/VR → 로봇 명령)
├── robot_backend.py            # 로봇 백엔드 (SDK, ROS2+IK, DexGarmentLab)
├── vr_subscriber.py            # VR 상태 ZMQ 수신기
├── data_recorder.py            # 에피소드 데이터 녹화
├── orchestrator.py             # 오케스트레이터 (4가지 운영 모드)
├── openpi_env_adapter.py       # OpenPI Runtime 환경 어댑터
├── run.py                      # CLI 실행 스크립트
└── launch.sh                   # 실행 가이드
```

## ROS2 토픽 맵

| 토픽 | 방향 | 메시지 | 설명 |
|------|------|--------|------|
| `/joint_states` | 시뮬→브리지 | `JointState` | 현재 관절 상태 |
| `/joint_commands` | 브리지→시뮬 | `JointState` | 관절 위치 명령 |
| `/cmd_vel` | 브리지→시뮬 | `Twist` | 모바일 베이스 속도 |
| `/rgb` | 시뮬→브리지 | `Image` | RGB 카메라 (640x480) |

## 문제 해결

| 증상 | 원인 | 해결 |
|------|------|------|
| `rclpy` import 실패 | ROS2 미설치 또는 미소싱 | `source /opt/ros/humble/setup.bash` |
| `rby1_sdk` import 실패 | SDK 미설치 | `cd rby1-sdk && pip install -e .` |
| Meta Quest 연결 안 됨 | 다른 네트워크 | PC와 Quest를 같은 Wi-Fi에 연결 |
| `/joint_states` 토픽 없음 | 시뮬레이터 미실행 | 시뮬레이터를 먼저 실행 |
| IK 수렴 실패 | 목표가 workspace 밖 | VR에서 너무 큰 움직임 피하기 |
| 시뮬 로봇 안 움직임 | 컨트롤러 미활성 | Isaac Sim: Play 클릭 / MuJoCo: teleop=false 확인 |
