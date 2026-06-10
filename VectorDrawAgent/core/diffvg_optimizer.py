from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional
import xml.etree.ElementTree as ET

import torch

from core.scene import VectorScene


def _load_pydiffvg():
    try:
        import pydiffvg  # type: ignore

        return pydiffvg
    except ImportError as exc:
        raise RuntimeError(
            "Cannot import pydiffvg. Build/install diffvg first, or run from a "
            "workspace where the local diffvg/pydiffvg package is importable."
        ) from exc


@dataclass
class OptimizationResult:
    final_loss: Optional[float]
    best_loss: Optional[float]
    accepted_steps: int
    rejected_steps: int


class DiffVGOptimizer:
    """Small diffvg facade with conservative checkpoint/rollback optimization."""

    def __init__(
        self,
        canvas_width: int,
        canvas_height: int,
        num_samples_x: int = 2,
        num_samples_y: int = 2,
        use_gpu: Optional[bool] = None,
    ) -> None:
        self.pydiffvg = _load_pydiffvg()
        self.canvas_width = canvas_width
        self.canvas_height = canvas_height
        self.num_samples_x = num_samples_x
        self.num_samples_y = num_samples_y
        if use_gpu is None:
            use_gpu = torch.cuda.is_available()
        self.pydiffvg.set_use_gpu(use_gpu)
        self.device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")

    def render(self, scene: VectorScene, seed: int = 0) -> torch.Tensor:
        scene_args = self.pydiffvg.RenderFunction.serialize_scene(
            scene.canvas_width,
            scene.canvas_height,
            scene.shapes,
            scene.shape_groups,
        )
        return self.pydiffvg.RenderFunction.apply(
            scene.canvas_width,
            scene.canvas_height,
            self.num_samples_x,
            self.num_samples_y,
            seed,
            None,
            *scene_args,
        )

    def save_png(self, image: torch.Tensor, output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.pydiffvg.imwrite(image.detach().cpu(), str(output_path), gamma=2.2)

    def save_svg(self, scene: VectorScene, output_path: Path) -> None:
        scene.validate()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.pydiffvg.save_svg(
            str(output_path),
            scene.canvas_width,
            scene.canvas_height,
            scene.shapes,
            scene.shape_groups,
        )
        self._attach_drawing_steps(output_path, scene)

    def save_steps(self, scene: VectorScene, output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        data = [step.to_dict() for step in sorted(scene.drawing_steps, key=lambda s: s.order)]
        output_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def save_drawing_process(self, scene: VectorScene, output_dir: Path) -> None:
        """Write step-by-step SVG/PNG frames using prefixes of the full scene."""
        output_dir.mkdir(parents=True, exist_ok=True)
        for index in range(1, len(scene.shapes) + 1):
            partial = VectorScene(
                canvas_width=scene.canvas_width,
                canvas_height=scene.canvas_height,
                shapes=scene.shapes[:index],
                shape_groups=scene.shape_groups[:index],
                drawing_steps=scene.drawing_steps[:index],
                source=scene.source,
            )
            frame_name = f"step_{index:02d}"
            image = self.render(partial, seed=0)
            self.save_png(image, output_dir / f"{frame_name}.png")
            self.save_svg(partial, output_dir / f"{frame_name}.svg")

    def optimize(
        self,
        scene: VectorScene,
        target: torch.Tensor,
        iterations: int = 100,
        lr: float = 0.01,
        optimize_geometry: bool = False,
    ) -> OptimizationResult:
        if iterations <= 0:
            return OptimizationResult(None, None, 0, 0)

        params = self._collect_trainable_params(scene, optimize_geometry=optimize_geometry)
        if not params:
            return OptimizationResult(None, None, 0, 0)

        target = target.to(self.device)
        optimizer = torch.optim.Adam(params, lr=lr)

        with torch.no_grad():
            current_loss = self._loss(self.render(scene, seed=0), target).item()
        best_loss = current_loss
        best_state = self._snapshot(params)
        accepted = 0
        rejected = 0

        for step in range(iterations):
            before = self._snapshot(params)
            optimizer.zero_grad()
            image = self.render(scene, seed=0)
            loss = self._loss(image, target)
            loss.backward()
            optimizer.step()
            self._clamp_params(params)

            with torch.no_grad():
                candidate_loss = self._loss(self.render(scene, seed=0), target).item()

            if candidate_loss <= current_loss:
                current_loss = candidate_loss
                accepted += 1
                if candidate_loss < best_loss:
                    best_loss = candidate_loss
                    best_state = self._snapshot(params)
            else:
                self._restore(params, before)
                self._reset_optimizer_state(optimizer)
                rejected += 1

        self._restore(params, best_state)
        return OptimizationResult(current_loss, best_loss, accepted, rejected)

    def load_target_image(self, image_path: Path) -> torch.Tensor:
        import skimage.io
        import skimage.transform

        image = skimage.io.imread(str(image_path))
        if image.ndim == 2:
            image = image[:, :, None].repeat(4, axis=2)
        if image.shape[2] == 3:
            alpha = image[:, :, :1] * 0 + 255
            image = torch.tensor(image, dtype=torch.float32)
            alpha = torch.tensor(alpha, dtype=torch.float32)
            image = torch.cat([image, alpha], dim=2)
        else:
            image = torch.tensor(image[:, :, :4], dtype=torch.float32)
        if image.max() > 1:
            image = image / 255.0
        if image.shape[0] != self.canvas_height or image.shape[1] != self.canvas_width:
            resized = skimage.transform.resize(
                image.cpu().numpy(),
                (self.canvas_height, self.canvas_width, 4),
                anti_aliasing=True,
            )
            image = torch.tensor(resized, dtype=torch.float32)
        return image.to(self.device)

    def _loss(self, image: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (image - target).pow(2).mean()

    def _collect_trainable_params(self, scene: VectorScene, optimize_geometry: bool) -> List[torch.Tensor]:
        params: List[torch.Tensor] = []
        if optimize_geometry:
            for shape in scene.shapes:
                for name in ("radius", "center", "points", "p_min", "p_max", "stroke_width"):
                    value = getattr(shape, name, None)
                    if isinstance(value, torch.Tensor) and value.is_floating_point():
                        value.requires_grad_(True)
                        params.append(value)
        for group in scene.shape_groups:
            for name in ("fill_color", "stroke_color"):
                value = getattr(group, name, None)
                if isinstance(value, torch.Tensor) and value.is_floating_point():
                    value.requires_grad_(True)
                    params.append(value)
        return params

    def _snapshot(self, params: Iterable[torch.Tensor]) -> Dict[int, torch.Tensor]:
        return {id(param): param.detach().clone() for param in params}

    def _restore(self, params: Iterable[torch.Tensor], state: Dict[int, torch.Tensor]) -> None:
        with torch.no_grad():
            for param in params:
                param.copy_(state[id(param)])

    def _clamp_params(self, params: Iterable[torch.Tensor]) -> None:
        with torch.no_grad():
            for param in params:
                if param.ndim > 0 and param.shape[-1] == 4:
                    param.clamp_(0.0, 1.0)

    def _reset_optimizer_state(self, optimizer: torch.optim.Optimizer) -> None:
        optimizer.state.clear()

    def _attach_drawing_steps(self, output_path: Path, scene: VectorScene) -> None:
        tree = ET.parse(output_path)
        root = tree.getroot()
        drawable_tags = {"circle", "ellipse", "path", "polygon", "rect"}
        nodes = [
            node
            for node in root.iter()
            if node.tag.rsplit("}", 1)[-1] in drawable_tags
        ]
        for node, step in zip(nodes, scene.drawing_steps):
            node.set("id", step.element_id)
            node.set("drawing_step", step.text)
            node.set("drawing_order", str(step.order))
            node.set("drawing_role", step.role)
        tree.write(output_path, encoding="utf-8", xml_declaration=True)
