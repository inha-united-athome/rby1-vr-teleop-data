"""
Pi05 RBY1 Action LoRA Training Config (for openpi)

이 파일은 openpi/src/openpi/training/config.py에 추가할 설정입니다.
직접 실행하는 파일이 아니며, openpi config.py의 _CONFIGS 리스트에 추가해야 합니다.

핵심 설정:
  - VLM (PaliGemma gemma_2b): 완전 freeze
  - Action Expert (gemma_300m): LoRA fine-tune (rank=32, alpha=32.0)
  - Batch size: 8
  - Steps: 20,000 (save every 5,000)
  - Normalization: quantile (joint-limit 기반 q01/q99)
  - Data: LeRobot v3 multi-task merged dataset
"""

# --- openpi config.py의 _CONFIGS 리스트에 아래 TrainConfig를 추가 ---

TRAINING_CONFIG = {
    "name": "pi05_rby1_action_lora_merged",
    "model": {
        "pi05": True,
        "paligemma_variant": "gemma_2b",           # VLM: frozen
        "action_expert_variant": "gemma_300m_lora",  # Action Expert: LoRA
    },
    "data": {
        "repo_id": "/path/to/merged_dataset",       # LeRobot v3 merged dataset path
        "assets": {"asset_id": "rby1"},              # norm_stats.json lookup key
        "prompt_from_task": True,                    # use tasks.parquet for prompts
        "action_sequence_keys": ["action"],
        "cameras": {
            "cam_high": "observation.images.cam_high",
            "cam_left_wrist": "observation.images.cam_left_wrist",
            "cam_right_wrist": "observation.images.cam_right_wrist",
        },
    },
    "freeze_filter": "gemma_300m_lora freeze filter (freezes VLM completely)",
    "ema_decay": None,
    "batch_size": 8,
    "num_train_steps": 20_000,
    "save_interval": 5000,
    "wandb_enabled": True,
}

# --- 실제 config.py에 추가할 코드 (복사-붙여넣기용) ---
"""
    TrainConfig(
        name="pi05_rby1_action_lora_merged",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b",
            action_expert_variant="gemma_300m_lora",
        ),
        data=SimpleDataConfig(
            repo_id="/path/to/a0315_merged",
            assets=AssetsConfig(asset_id="rby1"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[rby1_policy.RBY1Inputs(model_type=model.model_type)],
                outputs=[rby1_policy.RBY1Outputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
                action_sequence_keys=("action",),
                repack_transforms=_transforms.Group(
                    inputs=[
                        _transforms.RepackTransform(
                            {
                                "images": {
                                    "cam_high": "observation.images.cam_high",
                                    "cam_left_wrist": "observation.images.cam_left_wrist",
                                    "cam_right_wrist": "observation.images.cam_right_wrist",
                                },
                                "state": "observation.state",
                                "actions": "action",
                                "prompt": "prompt",
                            }
                        )
                    ]
                ),
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            str(pathlib.Path.home() / ".cache/openpi/openpi-assets/checkpoints/pi05_base/params")
        ),
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b",
            action_expert_variant="gemma_300m_lora",
        ).get_freeze_filter(),
        ema_decay=None,
        batch_size=8,
        num_train_steps=20_000,
        save_interval=5000,
        wandb_enabled=True,
    ),
"""
