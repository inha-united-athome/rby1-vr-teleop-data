[English](README.md) | 한국어

# RBY1 Inference — MuJoCo Simulation

학습된 Pi05 LoRA 모델을 MuJoCo 시뮬레이션 환경에서 추론 테스트.

### Drawer Pull — Success Episode (stride=3, 20K checkpoint)
![Inference Success](assets/images/inference_drawer_success.png)

> 📌 데이터 수집은 [`main`](../../tree/main) 브랜치, 학습 설정은 [`feature/training`](../../tree/feature/training) 브랜치를 참고하세요.

## Branches

| Branch | 설명 |
|--------|------|
| [`main`](../../tree/main) | 데이터 취득 — VR 텔레옵, 시뮬 녹화, 실제 로봇 레코딩 |
| [`feature/training`](../../tree/feature/training) | 학습 — openpi Pi05 LoRA 학습 설정, 데이터셋 병합, 정규화 통계 |
| **`feature/inference`** | **추론 — MuJoCo 시뮬 환경에서 학습된 모델 추론 (joint-space)** |

## Structure

```
mujoco_sim/
├── scripts/
│   ├── sim_launch.py           # MuJoCo 시뮬 + ROS2 (기존)
│   └── infer_joint.py          # Joint-space 추론 클라이언트
└── models/mujoco/
    ├── drawer_test.xml         # 서랍 열기 태스크 씬
    ├── home_rby1.xml           # 홈 환경 씬 (기존)
    └── ...
```

## infer_joint.py

openpi 정책 서버에 HTTP로 관측(이미지+관절)을 보내고 반환된 action으로 MuJoCo 시뮬을 제어.

### 주요 기능
- **Joint-space 임피던스 제어**: `τ = kp*(target-q) - kv*qdot` (IMP_KP=50, IMP_KV=10)
- **Multi-episode 평가**: `--episodes N` 으로 연속 N회 실행
- **환경 랜덤화**: `--randomize` 로 씬 내 물체 위치 랜덤
- **Action stride**: `--stride K` 로 K번째 action만 적용 (중간 건너뛰기)
- **성공 판정**: `SUCCESS_THRESHOLD` 기반 자동 감지 + 조기 종료
- **비디오 저장**: `--video output.mp4`

### 주요 파라미터

| 인자 | 기본값 | 설명 |
|------|--------|------|
| `--scene` | (필수) | MuJoCo XML 씬 경로 |
| `--host` | localhost | 정책 서버 호스트 |
| `--port` | 8000 | 정책 서버 포트 |
| `--prompt` | (필수) | 태스크 프롬프트 |
| `--max_steps` | 300 | 에피소드 최대 스텝 수 |
| `--stride` | 2 | Action chunk에서 stride번째 action 적용 |
| `--episodes` | 1 | 연속 실행 에피소드 수 |
| `--randomize` | false | 환경 랜덤화 활성화 |
| `--video` | None | 비디오 저장 경로 (.mp4) |

## Quick Start

```bash
# 1. 정책 서버 시작 (별도 터미널)
cd openpi
python scripts/serve_policy.py --port 8000 \
    policy:checkpoint \
    --policy.config pi05_rby1_action_lora_merged \
    --policy.dir "/path/to/checkpoints/19999"

# 2. 추론 실행
cd mujoco_sim/scripts
python infer_joint.py \
    --scene ../models/mujoco/drawer_test.xml \
    --host localhost --port 8000 \
    --prompt "Open the middle drawer of the cabinet" \
    --max_steps 300 --stride 3 \
    --episodes 5 --randomize \
    --video eval_result.mp4
```

### 출력 예시

```
=== Episode 1/5 ===
Cabinet Y = +0.090
Step 192: middle_level = -0.11 → SUCCESS (threshold: -0.10)

=== Results ===
Episode 1: SUCCESS (192 steps)
Episode 2: FAIL (300 steps)
Episode 3: SUCCESS (225 steps)
Success rate: 2/5 (40.0%)
```

## 그리퍼 변환

- 모델 출력 [0,1] (0=open, 1=close) → MuJoCo 토크
  - Right: `torque = 50 - 150 * close_value`
  - Left: `torque = -50 + 150 * close_value`
- 그리퍼 상태: MuJoCo `ctrl` 값 → [0,1] (반대 방향 변환)

## Dependencies
- MuJoCo 3.5.0
- openpi (Pi05 정책 서버)
- Python 3.10
