[English](README.md) | 한국어

# Inference — MuJoCo Simulation

학습된 Pi05 LoRA 모델을 MuJoCo 시뮬레이션 환경에서 추론 테스트.

### Drawer Pull — Success Episode (stride=3, 20K checkpoint)
![Inference Success](../assets/images/inference_drawer_success.png)

## 구조

```
inference/
├── infer_door.py               # 문 열기 추론 클라이언트 (WebSocket)
├── run_eval_door.py            # 그리드 평가 (NxN 비디오, 색상 테두리)
└── run_eval_door.sh            # 자동화 평가 파이프라인 (서버 시작 → 평가 → 정리)
mujoco_sim/
├── scripts/
│   ├── sim_launch.py           # MuJoCo 시뮬 + ROS2 (기존)
│   └── infer_joint.py          # 서랍 열기 joint-space 추론 클라이언트
└── models/mujoco/
    ├── drawer_test.xml         # 서랍 열기 태스크 씨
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
| `--prompt` | (필수) | 태스크 프롬프트 (예: "Open the middle drawer") |
| `--max_steps` | 300 | 에피소드 최대 스텝 수 |
| `--stride` | 2 | Action chunk에서 stride번째 action 적용 |
| `--episodes` | 1 | 연속 실행 에피소드 수 |
| `--randomize` | false | 환경 랜덤화 활성화 |
| `--video` | None | 비디오 저장 경로 (.mp4) |

### 사용 예시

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
    --max_steps 300 \
    --stride 3 \
    --episodes 5 \
    --randomize \
    --video eval_result.mp4
```

### 출력 예시

```
=== Episode 1/5 ===
Cabinet Y = +0.090
Step 50: middle_level = -0.02
Step 100: middle_level = -0.08
Step 192: middle_level = -0.11 → SUCCESS (threshold: -0.10)

=== Results ===
Episode 1: SUCCESS (192 steps)
Episode 2: FAIL (300 steps)
Episode 3: SUCCESS (225 steps)
...
Success rate: 2/5 (40.0%)
```

## drawer_test.xml

서랍 열기 태스크용 MuJoCo 씬:
- `cabinet_root` body (pos="0.65 0.30 0.75")
- `middle_level`: slide joint (range=[-0.16, 0.01], Y축)
- `middle_handle` site (pos="0 -0.10 0.110")  ← 로봇이 잡을 핸들
## infer_door.py

WebSocket 연결을 통한 문 열기 추론 클라이언트.

### 주요 기능
- **WebSocket 클라이언트**: `websocket_client_policy`를 사용한 실시간 스트리밍
- **축 기반 그립 검사**: 성공 = 문 힌지 각도 > 임계값 AND 그립 감지
- **도메인 랜덤화**: 에피소드마다 문 위치/방향 랜덤
- **FFmpeg 비디오**: 추론 중 직접 비디오 인코딩

### 사용법
```bash
python inference/infer_door.py \
    --scene mujoco_sim/models/mujoco/door_scene.xml \
    --host localhost --port 8000 \
    --prompt "Open the door" \
    --episodes 5 --randomize --video door_eval.mp4
```

## run_eval_door.py / run_eval_door.sh

문 열기 태스크 자동화 그리드 평가 파이프라인.

### 주요 기능
- **그리드 비디오**: NxN 합성 비디오, 녹색(성공)/빨간색(실패) 테두리
- **`--hinge both-split` 모드**: 좌/우 힌지 문 모두 평가
- **자동화 파이프라인** (`run_eval_door.sh`): 최신 체크포인트 자동 감지 → 서버 시작 → 평가 → 서버 종료
- **`--grid-only` 모드**: 기존 에피소드 비디오로 그리드만 재생성

### 사용법
```bash
# 전체 자동 평가
./inference/run_eval_door.sh /path/to/checkpoints

# 그리드 평가만 (수동)
python inference/run_eval_door.py \
    --scene mujoco_sim/models/mujoco/door_scene.xml \
    --episodes 8 --hinge both-split \
    --out-dir eval_results/
```
## 참고

- 그리퍼 액션 변환: 모델 출력 [0,1] (0=open, 1=close) → MuJoCo 토크
  - Right: `torque = 50 - 150 * close_value`
  - Left: `torque = -50 + 150 * close_value`
- 그리퍼 상태: MuJoCo `ctrl` 값 → [0,1] (반대 방향 변환)
