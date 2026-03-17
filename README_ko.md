[English](README.md) | 한국어

# RBY1 Datasets — LeRobot v3

RBY1 로봇 조작 태스크용 LeRobot v3 형식 데이터셋 (원본 + L/R 미러 증강).

> 📌 데이터 수집은 [`main`](../../tree/main), 학습은 [`feature/training`](../../tree/feature/training), 추론은 [`feature/inference`](../../tree/feature/inference) 브랜치를 참고하세요.

## Overview

| Dataset | Episodes | Frames | Size | 설명 |
|---------|----------|--------|------|------|
| `door_merged` | 82 | 19,871 | 57M | 문 열기 원본 (실제 로봇 텔레옵) |
| `door_augmented` | 164 | 39,742 | 133M | 문 열기 + L/R 미러 증강 |
| `a0315_merged` | 163 | 20,008 | 222M | 멀티태스크 원본 (4 tasks) |
| `a0315_augmented` | 326 | 40,016 | 413M | 멀티태스크 + L/R 미러 증강 |
| `a0315_drawer_only` | 70 | 14,458 | 56M | 서랍 태스크만 추출 |
| `a0315_drawer_augmented` | 140 | 28,916 | 140M | 서랍 + L/R 미러 증강 |

## Task Composition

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

## Data Format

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

## Mirror Augmentation

`augment_rby1_mirror.py`로 L/R 대칭 증강:
- **State/Action**: R_arm(7) ↔ L_arm(7) 스왑, R_grip ↔ L_grip 스왑, joint 1,2,4,6 부호 반전 (Y/Z축 대칭)
- **Video**: 수평 반전(hflip) + left_wrist ↔ right_wrist 카메라 스왑
- **검증**: `mirror(mirror(x)) == x` (involution) 통과

## Dataset Relationship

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
