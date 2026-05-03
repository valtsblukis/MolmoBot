"""
Minimal stub of MlSpacesDatasetConfigFactory for unpickling train_config.pkl.
Provides proper transforms for inference (same as pi0_droid_jointpos config).
"""
import dataclasses
import pathlib
from typing import Any

from openpi.training.config import DataConfigFactory, DataConfig, AssetsConfig, ModelTransformFactory
from openpi.models.model import BaseModelConfig, ModelType
import openpi.transforms as _transforms
from openpi.policies.droid_policy import DroidInputs, DroidOutputs


@dataclasses.dataclass(frozen=True)
class MlSpacesDatasetConfigFactory(DataConfigFactory):
    """Stub that allows unpickling and provides correct inference transforms."""
    joint_pos_actions: bool = True
    img_size: tuple[int, int] = (360, 640)
    augment_images: bool = True
    wrist_camera: str = "wrist_camera"
    exo_camera: str = "exo_camera_1"
    prompt_templates: Any = None
    prompt_sampling_prob_threshold: float = 0.15
    prompt_sampling_temperature: float = 4.0
    trim_episode_length: int = 0
    auxiliary_dataset_paths: dict = dataclasses.field(default_factory=dict)
    assets: AssetsConfig = dataclasses.field(default_factory=lambda: AssetsConfig(asset_id="molmobot"))

    def __setstate__(self, state: dict) -> None:
        for field in dataclasses.fields(self):
            if field.name not in state:
                if field.default is not dataclasses.MISSING:
                    state[field.name] = field.default
                elif field.default_factory is not dataclasses.MISSING:
                    state[field.name] = field.default_factory()
        self.__dict__.update(state)

    def create(self, assets_dirs: pathlib.Path, model_config: BaseModelConfig) -> DataConfig:
        """Create DataConfig with proper transforms for inference."""
        # Use the standard model transforms (tokenizer, image resize, etc.)
        model_transforms = ModelTransformFactory()(model_config)

        return DataConfig(
            data_transforms=_transforms.Group(
                inputs=[DroidInputs(model_type=ModelType.PI0)],
                outputs=[
                    _transforms.AbsoluteActions(_transforms.make_bool_mask(7, -1)),
                    DroidOutputs(),
                ],
            ),
            model_transforms=model_transforms,
            asset_id=self.assets.asset_id if self.assets else "molmobot",
            prompt_from_task=True,
        )
