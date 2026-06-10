from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import torch

from core.scene import DrawingStep, VectorScene


def _load_pydiffvg():
    try:
        import pydiffvg  # type: ignore

        return pydiffvg
    except ImportError as exc:
        raise RuntimeError(
            "Cannot import pydiffvg. Build/install diffvg before generating scenes."
        ) from exc


class RuleBasedVectorAgent:
    """Rule-based generator for a usable first vector scene.

    The rule layer deliberately creates a human drawing order: background first,
    large silhouettes next, then facial/detail strokes. For reference images, it
    creates a coarse vector color study that diffvg can refine without losing
    the readable structure.
    """

    def __init__(self, canvas_width: int = 256, canvas_height: int = 256) -> None:
        self.canvas_width = canvas_width
        self.canvas_height = canvas_height
        self.pydiffvg = _load_pydiffvg()

    def create_scene(
        self,
        prompt: Optional[str] = None,
        target_image: Optional[Path] = None,
    ) -> VectorScene:
        prompt_text = (prompt or "").lower()
        if target_image is not None and not ("cat" in prompt_text or "猫" in prompt_text):
            return self._image_bootstrap_scene(target_image)
        return self._cat_scene(prompt or "simple cat")

    def _cat_scene(self, source: str) -> VectorScene:
        pydiffvg = self.pydiffvg
        shapes = []
        groups = []
        steps: List[DrawingStep] = []

        def add(shape, fill, text: str, role: str, stroke=None) -> None:
            idx = len(shapes)
            element_id = f"cat_{idx:02d}_{role}"
            shape.id = element_id
            group = pydiffvg.ShapeGroup(
                shape_ids=torch.tensor([idx]),
                fill_color=None if fill is None else torch.tensor(fill, dtype=torch.float32),
                stroke_color=None if stroke is None else torch.tensor(stroke, dtype=torch.float32),
            )
            group.id = element_id
            shapes.append(shape)
            groups.append(group)
            steps.append(DrawingStep(element_id=element_id, order=idx + 1, text=text, role=role))

        add(
            pydiffvg.Rect(
                p_min=torch.tensor([0.0, 0.0]),
                p_max=torch.tensor([256.0, 256.0]),
                stroke_width=torch.tensor(0.1),
            ),
            [1.0, 0.98, 0.94, 1.0],
            "先铺一层温暖的浅色背景，让后面的轮廓更清楚。",
            "background",
        )
        add(
            pydiffvg.Ellipse(
                radius=torch.tensor([58.0, 46.0]),
                center=torch.tensor([128.0, 151.0]),
                stroke_width=torch.tensor(1.2),
            ),
            [0.93, 0.72, 0.47, 1.0],
            "用一个横向椭圆画出猫脸的主体轮廓。",
            "head",
        )
        add(
            pydiffvg.Ellipse(
                radius=torch.tensor([42.0, 34.0]),
                center=torch.tensor([128.0, 210.0]),
                stroke_width=torch.tensor(1.0),
            ),
            [0.88, 0.62, 0.38, 1.0],
            "在下方补一个柔软的身体，让形象不只停留在头像。",
            "body",
        )
        add(
            pydiffvg.Polygon(
                points=torch.tensor([[80.0, 123.0], [98.0, 62.0], [124.0, 113.0]]),
                is_closed=True,
                stroke_width=torch.tensor(1.0),
            ),
            [0.88, 0.61, 0.36, 1.0],
            "在左上方画尖耳朵，先建立猫的典型轮廓。",
            "left_ear",
        )
        add(
            pydiffvg.Polygon(
                points=torch.tensor([[132.0, 113.0], [158.0, 62.0], [176.0, 123.0]]),
                is_closed=True,
                stroke_width=torch.tensor(1.0),
            ),
            [0.88, 0.61, 0.36, 1.0],
            "在右上方画另一只耳朵，保持左右平衡。",
            "right_ear",
        )
        add(
            pydiffvg.Polygon(
                points=torch.tensor([[94.0, 111.0], [101.0, 80.0], [116.0, 112.0]]),
                is_closed=True,
                stroke_width=torch.tensor(0.5),
            ),
            [0.98, 0.78, 0.68, 1.0],
            "给左耳加一块浅粉内耳，增加层次。",
            "left_inner_ear",
        )
        add(
            pydiffvg.Polygon(
                points=torch.tensor([[140.0, 112.0], [155.0, 80.0], [162.0, 111.0]]),
                is_closed=True,
                stroke_width=torch.tensor(0.5),
            ),
            [0.98, 0.78, 0.68, 1.0],
            "给右耳加一块浅粉内耳，和左侧呼应。",
            "right_inner_ear",
        )
        add(
            pydiffvg.Circle(radius=torch.tensor(7.0), center=torch.tensor([106.0, 143.0])),
            [0.08, 0.07, 0.06, 1.0],
            "点上左眼，表情开始出现。",
            "left_eye",
        )
        add(
            pydiffvg.Circle(radius=torch.tensor(7.0), center=torch.tensor([150.0, 143.0])),
            [0.08, 0.07, 0.06, 1.0],
            "点上右眼，让视线稳定。",
            "right_eye",
        )
        add(
            pydiffvg.Circle(radius=torch.tensor(2.0), center=torch.tensor([108.0, 141.0])),
            [1.0, 1.0, 1.0, 0.95],
            "在左眼留一个小高光，让眼睛更有神。",
            "left_eye_highlight",
        )
        add(
            pydiffvg.Circle(radius=torch.tensor(2.0), center=torch.tensor([152.0, 141.0])),
            [1.0, 1.0, 1.0, 0.95],
            "在右眼也留出高光，保持一致。",
            "right_eye_highlight",
        )
        add(
            pydiffvg.Polygon(
                points=torch.tensor([[122.0, 158.0], [134.0, 158.0], [128.0, 167.0]]),
                is_closed=True,
                stroke_width=torch.tensor(0.8),
            ),
            [0.96, 0.44, 0.52, 1.0],
            "在脸中央画一个小三角鼻子。",
            "nose",
        )
        add(
            pydiffvg.Path(
                num_control_points=torch.tensor([1, 1]),
                points=torch.tensor(
                    [[128.0, 167.0], [118.0, 181.0], [106.0, 174.0], [138.0, 181.0], [150.0, 174.0]]
                ),
                is_closed=False,
                stroke_width=torch.tensor(1.8),
            ),
            None,
            "从鼻子向下画两段弯曲的嘴线。",
            "mouth",
            stroke=[0.10, 0.08, 0.07, 1.0],
        )

        whisker_specs = [
            ([[96.0, 156.0], [60.0, 146.0]], "从左脸颊向外画上方胡须。", "left_whisker_top"),
            ([[96.0, 164.0], [58.0, 164.0]], "从左脸颊向外画中间胡须。", "left_whisker_mid"),
            ([[96.0, 172.0], [62.0, 184.0]], "从左脸颊向外画下方胡须。", "left_whisker_bottom"),
            ([[160.0, 156.0], [196.0, 146.0]], "从右脸颊向外画上方胡须。", "right_whisker_top"),
            ([[160.0, 164.0], [198.0, 164.0]], "从右脸颊向外画中间胡须。", "right_whisker_mid"),
            ([[160.0, 172.0], [194.0, 184.0]], "从右脸颊向外画下方胡须。", "right_whisker_bottom"),
        ]
        for points, text, role in whisker_specs:
            start = points[0]
            end = points[1]
            middle = [(start[0] + end[0]) / 2.0, (start[1] + end[1]) / 2.0]
            add(
                pydiffvg.Path(
                    num_control_points=torch.tensor([0, 0]),
                    points=torch.tensor([start, middle, end]),
                    is_closed=False,
                    stroke_width=torch.tensor(1.4),
                ),
                None,
                text,
                role,
                stroke=[0.16, 0.13, 0.10, 1.0],
            )

        for x, role, text in [
            (111.0, "left_forehead_stripe", "最后在额头画一条短纹理，增加猫咪特征。"),
            (128.0, "middle_forehead_stripe", "再画中间的短纹理，让额头更有节奏。"),
            (145.0, "right_forehead_stripe", "补上右侧短纹理，完成整体表情。"),
        ]:
            start = [x, 119.0]
            middle = [x - 2.0, 125.5]
            end = [x - 4.0, 132.0]
            add(
                pydiffvg.Path(
                    num_control_points=torch.tensor([0, 0]),
                    points=torch.tensor([start, middle, end]),
                    is_closed=False,
                    stroke_width=torch.tensor(1.5),
                ),
                None,
                text,
                role,
                stroke=[0.48, 0.30, 0.18, 1.0],
            )

        scene = VectorScene(self.canvas_width, self.canvas_height, shapes, groups, steps, source=source)
        scene.validate()
        return scene

    def _image_bootstrap_scene(self, target_image: Optional[Path]) -> VectorScene:
        pydiffvg = self.pydiffvg
        colors = self._sample_image_grid(target_image, grid_size=8)
        shapes = []
        groups = []
        steps: List[DrawingStep] = []

        background = pydiffvg.Rect(
            p_min=torch.tensor([0.0, 0.0]),
            p_max=torch.tensor([float(self.canvas_width), float(self.canvas_height)]),
            stroke_width=torch.tensor(0.1),
        )
        background.id = "image_00_background"
        shapes.append(background)
        groups.append(
            pydiffvg.ShapeGroup(
                shape_ids=torch.tensor([0]),
                fill_color=torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32),
            )
        )
        steps.append(DrawingStep("image_00_background", 1, "先铺一层白色画布，避免透明背景干扰判断。", "background"))

        cell_w = self.canvas_width / 8
        cell_h = self.canvas_height / 8
        for row in range(8):
            for col in range(8):
                idx = len(shapes)
                x0 = col * cell_w
                y0 = row * cell_h
                shape = pydiffvg.Rect(
                    p_min=torch.tensor([x0, y0]),
                    p_max=torch.tensor([x0 + cell_w, y0 + cell_h]),
                    stroke_width=torch.tensor(0.1),
                )
                element_id = f"image_{idx:02d}_patch_r{row}_c{col}"
                shape.id = element_id
                group = pydiffvg.ShapeGroup(
                    shape_ids=torch.tensor([idx]),
                    fill_color=torch.tensor(colors[row][col], dtype=torch.float32),
                )
                group.id = element_id
                shapes.append(shape)
                groups.append(group)
                steps.append(
                    DrawingStep(
                        element_id=element_id,
                        order=idx + 1,
                        role="color_patch",
                        text=f"观察参考图第 {row + 1} 行第 {col + 1} 列的主色，先铺一个简化色块。",
                    )
                )

        # Add a few soft contour strokes to make the vector result feel drawn,
        # not just pixelated.
        for points, text, role in [
            ([[24.0, 96.0], [80.0, 52.0], [144.0, 56.0], [224.0, 112.0]], "用一条柔和曲线概括画面上半部分的明暗边界。", "upper_contour"),
            ([[28.0, 172.0], [92.0, 204.0], [168.0, 196.0], [228.0, 156.0]], "再用一条曲线概括下半部分的轮廓走向。", "lower_contour"),
        ]:
            idx = len(shapes)
            shape = pydiffvg.Path(
                num_control_points=torch.tensor([2]),
                points=torch.tensor(points),
                is_closed=False,
                stroke_width=torch.tensor(1.2),
            )
            element_id = f"image_{idx:02d}_{role}"
            shape.id = element_id
            group = pydiffvg.ShapeGroup(
                shape_ids=torch.tensor([idx]),
                fill_color=None,
                stroke_color=torch.tensor([0.12, 0.12, 0.12, 0.35]),
            )
            group.id = element_id
            shapes.append(shape)
            groups.append(group)
            steps.append(DrawingStep(element_id, idx + 1, text, role))

        scene = VectorScene(self.canvas_width, self.canvas_height, shapes, groups, steps, source=str(target_image))
        scene.validate()
        return scene

    def _sample_image_grid(self, image_path: Optional[Path], grid_size: int) -> List[List[List[float]]]:
        fallback = [
            [[0.95, 0.93, 0.88, 1.0] for _ in range(grid_size)]
            for _ in range(grid_size)
        ]
        if image_path is None or not image_path.exists():
            return fallback
        try:
            import numpy as np
            import skimage.io
            import skimage.transform

            image = skimage.io.imread(str(image_path))
            if image.ndim == 2:
                image = np.repeat(image[:, :, None], 3, axis=2)
            image = image[:, :, :3].astype("float32")
            if image.max() > 1.0:
                image = image / 255.0
            small = skimage.transform.resize(image, (grid_size, grid_size), anti_aliasing=True)
            return [
                [[float(color[0]), float(color[1]), float(color[2]), 1.0] for color in row]
                for row in small
            ]
        except Exception:
            return fallback
