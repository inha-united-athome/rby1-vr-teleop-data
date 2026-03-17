[English](README.md) | 한국어

# RBY1 Training — Pi05 LoRA Fine-tuning

openpi 프레임워크 기반 Pi05 모델의 RBY1 LoRA fine-tuning 설정 및 스크립트.

### Training Loss (20K steps, merged dataset)
![Training Loss Curve](assets/images/training_loss_curve.png)

> 📌 데이터 수집은 [`main`](../../tree/main) 브랜치, 추론 테스트는 [`feature/inference`](../../tree/feature/inference) 브랜치를 참고하세요.

## Branches

| Branch | 설명 |
|--------|------|
| [`main`](../../tree/main) | 데이터 취득 — VR 텔레옵, 시뮬 녹화, 실제 로봇 레코딩 |
| **`feature/training`** | **학습 — openpi Pi05 LoRA 학습 설정, 데이터셋 병합, 정규화 통계** |
| [`feature/inference`](../../tree/feature/inference) | 추론 — MuJoCo 시뮬 환경에서 학습된 모델 추론 (joint-space) |
| [`feature/dataset`](../../tree/feature/dataset) | 데이터셋 — LeRobot v3 형식 원본 + 미러 증강 데이터 (git-lfs) |

## Structure

```
training/
├── train_rby1.sh                   # 범용 학습 실행 스크립트
├── train_door.sh                   # 문 열기 전용 학습 스크립트
└── openpi_config/
    ├── training_config.py          # openpi TrainConfig 설정 (6개 구성, 참조/복사용)
    ├── rby1_policy.py              # RBY1 전용 데이터 변환 (입출력 transform)
    ├── norm_stats.json             # 학습에 사용된 정규화 통계 (최종)
    └── norm_stats_joint_limits.json # 관절 한계 기반 q01/q99 원본
scripts/
├── augment_rby1_mirror.py          # L/R 미러 증강 (통합 스크립트)
├── merge_datasets_a0315.py         # 멀티태스크 데이터셋 병합
├── merge_door_datasets.py          # 문 열기 데이터셋 병합
└── merge_drawer_only.py            # 서랍 태스크만 추출/병합
```

## 학습 구성

| Config Name | LoRA 대상 | 데이터셋 | Steps |
|-------------|------------|----------|-------|
| `pi05_rby1_lora` | VLM + Action | single | 10K |
| `pi05_rby1_action_lora` | Action only | single | 5K |
| `pi05_rby1_action_lora_merged` | Action only | a0315_augmented | 20K |
| `pi05_rby1_door_action_lora` | Action only | door_augmented | 10K |
| `pi05_rby1_drawer_lora` | Action only | a0315_drawer_augmented | 40K |
| `pi05_rby1_vlm_lora_merged` | VLM + Action | a0315_augmented | 20K |

공통 설정: Pi05 (PaliGemma + Gemma Action Expert), LoRA rank=32, flow matching loss, quantile 정규화 (q01/q99 = 물리적 관절 한계).

## Normalization 전략

데이터 기반 quantile이 아닌 **물리적 관절 한계**를 q01/q99로 사용:
- 서로 다른 태스크의 관절 분포 편향 방지
- 그리퍼: [0, 1] 범위 그대로 유지
- `norm_stats_joint_limits.json` → openpi `assets/{config}/rby1/norm_stats.json`에 복사

## 데이터셋 병합 & 증강

| 스크립트 | 출력 | 설명 |
|----------|------|------|
| `scripts/merge_datasets_a0315.py` | a0315_merged | 4개 태스크 멀티소스 데이터 병합 |
| `scripts/merge_door_datasets.py` | door_merged | 문 열기 데이터만 병합 |
| `scripts/merge_drawer_only.py` | a0315_drawer_only | a0315에서 서랍 태스크만 추출 |
| `scripts/augment_rby1_mirror.py` | *_augmented | L/R 미러 증강 (모든 데이터셋) |

병합 스크립트 공통: episode/frame index 재매핑, tasks.parquet 통합, 그리퍼 토크 → [0,1] 변환, 비디오 프레임 수 검증.

## Quick Start

### 1. 데이터셋 병합 & 증강
```bash
# 데이터셋 병합
python scripts/merge_datasets_a0315.py
python scripts/merge_door_datasets.py
python scripts/merge_drawer_only.py

# 미러 증강
python scripts/augment_rby1_mirror.py --src door_merged --out door_augmented
```

### 2. openpi 설정 추가
```bash
# training/openpi_config/rby1_policy.py → openpi/src/openpi/policies/
# training/openpi_config/training_config.py 내용 → openpi config.py에 추가
# training/openpi_config/norm_stats.json → openpi/assets/{config_name}/rby1/
```

### 3. 학습 실행
```bash
# 멀티태스크 (범용)
./training/train_rby1.sh pi05_rby1_action_lora_merged rby1_merged_action_lora

# 문 열기 전용
./training/train_door.sh

# 이어서 학습
./training/train_rby1.sh pi05_rby1_action_lora_merged rby1_merged_action_lora --resume
```

### 4. 체크포인트 서빙
```bash
cd openpi
python scripts/serve_policy.py --port 8000 \
    policy:checkpoint \
    --policy.config pi05_rby1_door_action_lora \
    --policy.dir "/path/to/checkpoints/9999"
```

## Dependencies
- openpi (Pi05 + JAX/Flax)
- LeRobot v3.0
- Python 3.10
