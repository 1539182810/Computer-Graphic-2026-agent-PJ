# primitive_proposer.py

import cv2
import numpy as np


class PrimitiveProposer:

    def __init__(
        self,
        width=512,
        height=512
    ):
        self.width = width
        self.height = height

    # ==================================
    # Error Map
    # ==================================

    def compute_error_map(self, target_img, rendered_img):
        """
        target_img, rendered_img: numpy array, shape [H, W, 3], range 0~255
        自动把 target resize 到 rendered 的尺寸。
        """

        if target_img is None:
            raise ValueError("target_img is None")

        if rendered_img is None:
            raise ValueError("rendered_img is None")

        if target_img.ndim == 2:
            target_img = cv2.cvtColor(target_img, cv2.COLOR_GRAY2BGR)

        if rendered_img.ndim == 2:
            rendered_img = cv2.cvtColor(rendered_img, cv2.COLOR_GRAY2BGR)

        if target_img.shape[:2] != rendered_img.shape[:2]:
            target_img = cv2.resize(
                target_img,
                (rendered_img.shape[1], rendered_img.shape[0]),
                interpolation=cv2.INTER_AREA
            )

        diff = np.abs(
            target_img.astype(np.float32)
            - rendered_img.astype(np.float32)
        )

        error = diff.mean(axis=2)

        error = error / (error.max() + 1e-6)

        return error

    # ==================================
    # Region Extraction
    # ==================================

    def find_error_regions(
        self,
        error_map,
        threshold=0.25,
        max_regions=15
    ):

        binary = (
            error_map > threshold
        ).astype(np.uint8) * 255

        kernel = np.ones(
            (5, 5),
            np.uint8
        )

        binary = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            kernel
        )

        contours, _ = cv2.findContours(
            binary,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        regions = []

        for cnt in contours:

            x, y, w, h = cv2.boundingRect(
                cnt
            )

            area = w * h

            if area < 8:
                continue

            local_error = error_map[
                y:y+h,
                x:x+w
            ]

            mean_error = float(
                np.mean(local_error)
            )

            max_error = float(
                np.max(local_error)
            )

            score = (
                mean_error * 0.6
                + max_error * 0.4
            ) * np.sqrt(area)

            regions.append({

                "bbox_abs":
                    [x, y, x+w, y+h],

                "area":
                    area,

                "mean_error":
                    mean_error,

                "max_error":
                    max_error,

                "score":
                    score
            })

        regions = sorted(
            regions,
            key=lambda r: r["score"],
            reverse=True
        )

        return regions[:max_regions]

    # ==================================
    # Primitive Type
    # ==================================

    def choose_primitive(
        self,
        stage,
        area
    ):

        if stage == 1:

            return (
                "rect",
                "background_patch"
            )

        elif stage == 2:

            if area > 10000:
                return (
                    "ellipse",
                    "structure_patch"
                )

            return (
                "path",
                "structure_patch"
            )

        elif stage == 3:

            return (
                "path",
                "secondary_patch"
            )

        elif stage == 4:

            return (
                "polygon",
                "detail_patch"
            )

        else:

            return (
                "path",
                "brush_stroke"
            )

    # ==================================
    # Proposal
    # ==================================

    def propose_for_stage(
        self,
        stage,
        error_regions
    ):

        proposals = []

        for i, region in enumerate(
            error_regions
        ):

            x1, y1, x2, y2 = region[
                "bbox_abs"
            ]

            w = x2 - x1
            h = y2 - y1

            cx = x1 + w / 2
            cy = y1 + h / 2

            primitive_type, semantic = (
                self.choose_primitive(
                    stage,
                    region["area"]
                )
            )

            bbox = [
                x1 / self.width,
                y1 / self.height,
                x2 / self.width,
                y2 / self.height
            ]

            importance = min(
                1.0,
                region["score"] / 100.0
            )

            proposals.append({

                "id":
                    f"stage{stage}_proposal_{i}",

                "layer":
                    stage,

                "semantic":
                    semantic,

                "primitive":
                    primitive_type,

                "bbox":
                    bbox,

                "center":
                    [cx, cy],

                "size":
                    [w, h],

                "importance":
                    importance,

                "mean_error":
                    region["mean_error"],

                "max_error":
                    region["max_error"],

                "score":
                    region["score"],

                "opacity":
                    0.65,

                "preserve":
                    False,

                "max_move":
                    50.0
            })

        return proposals