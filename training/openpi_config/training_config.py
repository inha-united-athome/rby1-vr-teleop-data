"""
Pi05 RBY1 Training Configs (for openpi)

이 파일의 TrainConfig들을 openpi/src/openpi/training/config.py의 _CONFIGS 리스트에 추가합니다.
직접 실행하는 파일이 아닙니다.

사전 준비:
  1. rby1_policy.py를 openpi/src/openpi/policies/에 복사
  2. config.py 상단에 from openpi.policies import rby1_policy 추가
  3. repo_id 경로를 실제 데이터셋 경로로 수정

Configs:
  Name                            LoRA Target      Dataset      Steps
  pi05_rby1_lora                  VLM + Action     single        10K
  pi05_rby1_action_lora           Action only      single         5K
  pi05_rby1_action_lora_merged    Action only      merged        20K
  pi05_rby1_door_action_lora      Action only      door_aug      10K
  pi05_rby1_drawer_lora           Action only      drawer_aug    40K
  pi05_rby1_vlm_lora_merged       VLM + Action     merged        20K

State vector: [R_arm(7) | L_arm(7) | R_grip(1) | L_grip(1)] = 16 dims
"""

# config.py의 _CONFIGS 리스트에 아래 항목들을 추가
# import: from openpi.policies import rby1_policy

CONFIGS = """
    # RBY1 bimanual robot configs.
    TrainConfig(
        name="pi05_rby1_lora",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ),
        data=SimpleDataConfig(
            repo_id="<DATASET_PATH>",
            assets=AssetsConfig(asset_id="rby1"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[rby1_policy.RBY1Inputs(model_type=model.model_type)],
                outputs=[rby1_policy.RBY1Outputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
                action_sequence_keys=("action",),
                repack_transforms=_transforms.Group(
                    inputs=[_transforms.RepackTransform({
                        "images": {
                            "cam_high": "observation.images.cam_high",
                            "cam_left_wrist": "observation.images.cam_left_wrist",
                            "cam_right_wrist": "observation.images.cam_right_wrist",
                        },
                        "state": "observation.state",
                        "actions": "action",
                        "prompt": "prompt",
                    })],
                ),
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            str(pathlib.Path.home() / ".cache/openpi/openpi-assets/checkpoints/pi05_base/params")
        ),
        freeze_filter=pi0_config.Pi0Config(
            pi05=True, paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora",
        ).get_freeze_filter(),
        ema_decay=None, batch_size=8, num_train_steps=10_000, save_interval=2000, wandb_enabled=True,
    ),
    TrainConfig(
        name="pi05_rby1_action_lora",
        model=pi0_config.Pi0Config(pi05=True, paligemma_variant="gemma_2b", action_expert_variant="gemma_300m_lora"),
        data=SimpleDataConfig(
            repo_id="<DATASET_PATH>",
            assets=AssetsConfig(asset_id="rby1"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[rby1_policy.RBY1Inputs(model_type=model.model_type)],
                outputs=[rby1_policy.RBY1Outputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True, action_sequence_keys=("action",),
                repack_transforms=_transforms.Group(
                    inputs=[_transforms.RepackTransform({
                        "images": {
                            "cam_high": "observation.images.cam_high",
                            "cam_left_wrist": "observation.images.cam_left_wrist",
                            "cam_right_wrist": "observation.images.cam_right_wrist",
                        },
                        "state": "observation.state", "actions": "action", "prompt": "prompt",
                    })],
                ),
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            str(pathlib.Path.home() / ".cache/openpi/openpi-assets/checkpoints/pi05_base/params")
        ),
        freeze_filter=pi0_config.Pi0Config(
            pi05=True, paligemma_variant="gemma_2b", action_expert_variant="gemma_300m_lora",
        ).get_freeze_filter(),
        ema_decay=None, batch_size=8, num_train_steps=5_000, save_interval=1000, wandb_enabled=True,
    ),
    TrainConfig(
        name="pi05_rby1_action_lora_merged",
        model=pi0_config.Pi0Config(pi05=True, paligemma_variant="gemma_2b", action_expert_variant="gemma_300m_lora"),
        data=SimpleDataConfig(
            repo_id="<MERGED_DATASET_PATH>",        # a0315_augmented
            ...  # same data_transforms as above
        ),
        ...  # same weight_loader, freeze_filter
        batch_size=8, num_train_steps=20_000, save_interval=5000, wandb_enabled=True,
    ),
    TrainConfig(
        name="pi05_rby1_door_action_lora",
        exp_name="rby1_door_action_lora",
        model=pi0_config.Pi0Config(pi05=True, paligemma_variant="gemma_2b", action_expert_variant="gemma_300m_lora"),
        data=SimpleDataConfig(
            repo_id="<DOOR_AUGMENTED_PATH>",        # door_augmented
            ...  # same data_transforms, but uses _224 camera variants:
            # "cam_high": "observation.images.cam_high_224",
            # "cam_left_wrist": "observation.images.cam_left_wrist_224",
            # "cam_right_wrist": "observation.images.cam_right_wrist_224",
        ),
        ...  # same weight_loader, freeze_filter
        batch_size=8, num_train_steps=10_000, save_interval=5000, wandb_enabled=True,
    ),
    TrainConfig(
        name="pi05_rby1_drawer_lora",
        model=pi0_config.Pi0Config(pi05=True, paligemma_variant="gemma_2b", action_expert_variant="gemma_300m_lora"),
        data=SimpleDataConfig(
            repo_id="<DRAWER_AUGMENTED_PATH>",      # a0315_drawer_augmented
            ...  # same data_transforms
        ),
        ...  # same weight_loader, freeze_filter
        batch_size=8, num_train_steps=40_000, save_interval=5000, wandb_enabled=True,
    ),
    TrainConfig(
        name="pi05_rby1_vlm_lora_merged",
        model=pi0_config.Pi0Config(pi05=True, paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"),
        data=SimpleDataConfig(
            repo_id="<MERGED_DATASET_PATH>",        # a0315_augmented
            ...  # same data_transforms
        ),
        ...  # freeze_filter uses gemma_2b_lora
        batch_size=4, num_train_steps=20_000, save_interval=5000, wandb_enabled=True,
    ),
"""
