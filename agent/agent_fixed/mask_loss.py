# mask_loss.py

import torch
import cv2
import numpy as np


class MaskLoss:

    def __init__(
        self,
        metadata=None,
        width=512,
        height=512,
        device=None
    ):

        self.metadata = metadata or []

        self.width = width
        self.height = height

        if device is None:
            self.device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )
        else:
            self.device = device

    # ==================================
    # Basic Mask
    # ==================================

    def bbox_to_mask(
        self,
        bbox
    ):

        mask = np.zeros(
            (
                self.height,
                self.width
            ),
            dtype=np.float32
        )

        if bbox is None:
            return torch.zeros(
                (
                    self.height,
                    self.width,
                    1
                ),
                device=self.device
            )

        x1, y1, x2, y2 = bbox

        x1 = int(x1 * self.width)
        y1 = int(y1 * self.height)

        x2 = int(x2 * self.width)
        y2 = int(y2 * self.height)

        x1 = max(0, x1)
        y1 = max(0, y1)

        x2 = min(self.width, x2)
        y2 = min(self.height, y2)

        mask[y1:y2, x1:x2] = 1.0

        mask = cv2.GaussianBlur(
            mask,
            (21, 21),
            0
        )

        mask = torch.from_numpy(
            mask
        ).float()

        mask = mask.to(
            self.device
        )

        mask = mask.unsqueeze(-1)

        return mask

    # ==================================
    # Current Stage Mask
    # ==================================

    def build_stage_mask(
        self,
        painting_plan,
        stage
    ):

        mask = torch.zeros(
            (
                self.height,
                self.width,
                1
            ),
            device=self.device
        )

        for layer in painting_plan["layers"]:

            if layer["stage"] != stage:
                continue

            for obj in layer.get(
                "objects",
                []
            ):

                bbox = obj.get(
                    "bbox"
                )

                if bbox is None:
                    continue

                mask = torch.maximum(
                    mask,
                    self.bbox_to_mask(
                        bbox
                    )
                )

        return mask.clamp(
            0,
            1
        )

    # ==================================
    # Accumulated Mask
    # ==================================

    def build_accumulated_mask(
        self,
        painting_plan,
        stage
    ):

        mask = torch.zeros(
            (
                self.height,
                self.width,
                1
            ),
            device=self.device
        )

        for layer in painting_plan["layers"]:

            if layer["stage"] > stage:
                continue

            for obj in layer.get(
                "objects",
                []
            ):

                bbox = obj.get(
                    "bbox"
                )

                if bbox is None:
                    continue

                mask = torch.maximum(
                    mask,
                    self.bbox_to_mask(
                        bbox
                    )
                )

        return mask.clamp(
            0,
            1
        )

    # ==================================
    # Semantic Mask
    # ==================================

    def build_semantic_mask(
        self,
        painting_plan,
        semantic_name
    ):

        mask = torch.zeros(
            (
                self.height,
                self.width,
                1
            ),
            device=self.device
        )

        for layer in painting_plan["layers"]:

            for obj in layer.get(
                "objects",
                []
            ):

                if obj.get(
                    "semantic_type"
                ) != semantic_name:

                    continue

                bbox = obj.get(
                    "bbox"
                )

                if bbox is None:
                    continue

                mask = torch.maximum(
                    mask,
                    self.bbox_to_mask(
                        bbox
                    )
                )

        return mask

    # ==================================
    # Loss
    # ==================================

    def masked_image_loss(
        self,
        rendered,
        target,
        mask
    ):

        return torch.mean(
            (
                (
                    rendered
                    - target
                )
                * mask
            ) ** 2
        )

    def outside_penalty(
        self,
        rendered_delta,
        allowed_mask
    ):

        outside = (
            1.0
            - allowed_mask
        )

        return torch.mean(
            (
                rendered_delta
                * outside
            ) ** 2
        )

    # ==================================
    # Background Protection
    # ==================================

    def background_preserve_loss(
        self,
        rendered,
        target,
        background_mask
    ):

        return torch.mean(
            (
                (
                    rendered
                    - target
                )
                * background_mask
            ) ** 2
        )

    # ==================================
    # Total
    # ==================================

    def total_mask_loss(
        self,
        rendered,
        target,
        stage_mask,
        rendered_delta=None,
        outside_weight=0.5,
        background_mask=None,
        background_weight=0.5
    ):

        loss = self.masked_image_loss(
            rendered,
            target,
            stage_mask
        )

        if rendered_delta is not None:

            loss += (
                outside_weight
                * self.outside_penalty(
                    rendered_delta,
                    stage_mask
                )
            )

        if background_mask is not None:

            loss += (
                background_weight
                * self.background_preserve_loss(
                    rendered,
                    target,
                    background_mask
                )
            )

        return loss