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

## Structure

```
training/
├── train_rby1.sh                   # 학습 실행 스크립트
└── openpi_config/
    ├── training_config.py          # openpi TrainConfig 설정 (참조/복사용)
    ├── rby1_policy.py              # RBY1 전용 데이터 변환 (입출력 transform)
    ├── norm_stats.json             # 학습에 사용된 정규화 통계 (최종)
    └── norm_stats_joint_limits.json # 관절 한계 기반 q01/q99 원본
scripts/
└── merge_datasets_a0315.py         # 다중 LeRobot 데이터셋 병합 스크립트
```

## 학습 설정

| 항목 | 값 |
|------|-----|
| 모델 | Pi05 (PaliGemma + Gemma Action Expert) |
| VLM | gemma_2b — **완전 freeze** |
| Action Expert | gemma_300m — **LoRA** (rank=32, alpha=32.0) |
| Batch size | 8 |
| Steps | 20,000 |
| Save interval | 5,000 steps |
| Normalization | Quantile (q01/q99 = 물리적 관절 한계) |
| Loss | Flow matching loss |

## Normalization 전략

데이터 기반 quantile이 아닌 **물리적 관절 한계**를 q01/q99로 사용:
- 서로 다른 태스크의 관절 분포 편향 방지
- 그리퍼: [0, 1] 범위 그대로 유지
- `norm_stats_joint_limits.json` → openpi `assets/{config}/rby1/norm_stats.json`에 복사

## 데이터셋 병합

`scripts/merge_datasets_a0315.py`:
- 여러 개의 LeRobot v3 데이터셋을 하나로 병합
- episode/frame index 재매핑, tasks.parquet 통합
- 그리퍼 토크 → [0,1] 자동 변환 (sim 데이터)
- 비디오 프레임 수 검증 + OOB 에피소드 스킵

## Quick Start

### 1. 데이터셋 병합
```bash
python scripts/merge_datasets_a0315.py
```

### 2. openpi 설정 추가
```bash
# training/openpi_config/rby1_policy.py → openpi/src/openpi/policies/
# training/openpi_config/training_config.py 내용 → openpi config.py에 추가
# training/openpi_config/norm_stats.json → openpi/assets/{config_name}/rby1/
```

### 3. 학습 실행
```bash
# 새로 시작
./training/train_rby1.sh pi05_rby1_action_lora_merged rby1_merged_action_lora

# 이어서 학습
./training/train_rby1.sh pi05_rby1_action_lora_merged rby1_merged_action_lora --resume
```

### 4. 체크포인트 서빙
```bash
cd openpi
python scripts/serve_policy.py --port 8000 \
    policy:checkpoint \
    --policy.config pi05_rby1_action_lora_merged \
    --policy.dir "/path/to/checkpoints/19999"
```

## Dependencies
- openpi (Pi05 + JAX/Flax)
- LeRobot v3.0
- Python 3.10
