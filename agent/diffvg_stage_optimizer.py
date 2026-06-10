# diffvg_stage_optimizer.py

import json
import torch
import pydiffvg
import skimage.io
import cv2

from constraint_loss import ConstraintLoss
from mask_loss import MaskLoss


class DiffVGStageOptimizer:

    def __init__(self, device=None):
        self.device = device or pydiffvg.get_device()

    def load_target(self, image_path, width=512, height=512):
        target = skimage.io.imread(image_path)

        if target.ndim == 2:
            target = target[:, :, None].repeat(3, axis=2)

        if target.shape[-1] == 4:
            target = target[:, :, :3]

        target = cv2.resize(
            target,
            (width, height),
            interpolation=cv2.INTER_AREA
        )

        target = torch.from_numpy(target).float() / 255.0
        return target.to(self.device)

    def load_svg(self, svg_path):
        return pydiffvg.svg_to_scene(svg_path)

    def set_requires_grad(self, shape, flag):
        if isinstance(shape, pydiffvg.Path):
            shape.points.requires_grad = flag

        elif isinstance(shape, pydiffvg.Circle):
            shape.center.requires_grad = flag
            shape.radius.requires_grad = flag

        elif isinstance(shape, pydiffvg.Ellipse):
            shape.center.requires_grad = flag
            shape.radius.requires_grad = flag

        elif isinstance(shape, pydiffvg.Polygon):
            shape.points.requires_grad = flag

        elif isinstance(shape, pydiffvg.Rect):
            shape.p_min.requires_grad = flag
            shape.p_max.requires_grad = flag

    def freeze_by_metadata(self, shapes, metadata, current_stage):
        meta_by_index = {
            item["shape_index"]: item
            for item in metadata
        }

        for i, shape in enumerate(shapes):
            meta = meta_by_index.get(i)

            if meta is None:
                self.set_requires_grad(shape, False)
                continue

            shape_stage = meta.get("layer", 999)

            if shape_stage < current_stage:
                self.set_requires_grad(shape, False)
            else:
                self.set_requires_grad(shape, True)

    def collect_trainable_params(self, shapes, shape_groups):
        point_vars = []
        color_vars = []

        for shape in shapes:
            if isinstance(shape, pydiffvg.Path):
                if shape.points.requires_grad:
                    point_vars.append(shape.points)

            elif isinstance(shape, pydiffvg.Circle):
                if shape.center.requires_grad:
                    point_vars.append(shape.center)
                if shape.radius.requires_grad:
                    point_vars.append(shape.radius)

            elif isinstance(shape, pydiffvg.Ellipse):
                if shape.center.requires_grad:
                    point_vars.append(shape.center)
                if shape.radius.requires_grad:
                    point_vars.append(shape.radius)

            elif isinstance(shape, pydiffvg.Polygon):
                if shape.points.requires_grad:
                    point_vars.append(shape.points)

            elif isinstance(shape, pydiffvg.Rect):
                if shape.p_min.requires_grad:
                    point_vars.append(shape.p_min)
                if shape.p_max.requires_grad:
                    point_vars.append(shape.p_max)

        for group in shape_groups:
            if group.fill_color is not None:
                group.fill_color.requires_grad = True
                color_vars.append(group.fill_color)

            if group.stroke_color is not None:
                group.stroke_color.requires_grad = True
                color_vars.append(group.stroke_color)

        return point_vars, color_vars

    def render(self, canvas_width, canvas_height, shapes, shape_groups, seed=0):
        scene_args = pydiffvg.RenderFunction.serialize_scene(
            canvas_width,
            canvas_height,
            shapes,
            shape_groups
        )

        img = pydiffvg.RenderFunction.apply(
            canvas_width,
            canvas_height,
            2,
            2,
            seed,
            None,
            *scene_args
        )

        return img[:, :, :3]

    def clamp_colors(self, shape_groups):
        for group in shape_groups:
            if group.fill_color is not None:
                group.fill_color.data.clamp_(0.0, 1.0)

            if group.stroke_color is not None:
                group.stroke_color.data.clamp_(0.0, 1.0)

    def optimize_stage(
        self,
        svg_path,
        target_path,
        painting_plan_path,
        metadata_path,
        current_stage,
        num_iter=100,
        lr_geometry=0.01,
        lr_color=0.01,
        output_svg="optimized_stage.svg",
        use_mask_loss=True,
        use_constraint_loss=True
    ):
        with open(painting_plan_path, "r", encoding="utf-8") as f:
            painting_plan = json.load(f)

        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        canvas_width, canvas_height, shapes, shape_groups = self.load_svg(svg_path)

        target = self.load_target(
            target_path,
            width=canvas_width,
            height=canvas_height
        )

        self.freeze_by_metadata(
            shapes=shapes,
            metadata=metadata,
            current_stage=current_stage
        )

        point_vars, color_vars = self.collect_trainable_params(
            shapes,
            shape_groups
        )

        params = []

        if point_vars:
            params.append({
                "params": point_vars,
                "lr": lr_geometry
            })

        if color_vars:
            params.append({
                "params": color_vars,
                "lr": lr_color
            })

        if not params:
            print(f"Stage {current_stage}: no trainable parameters.")
            pydiffvg.save_svg(
                output_svg,
                canvas_width,
                canvas_height,
                shapes,
                shape_groups
            )
            return output_svg

        optimizer = torch.optim.Adam(params)

        constraint_loss_fn = ConstraintLoss(
            shapes,
            metadata
        )

        mask_loss_fn = MaskLoss(
            metadata=metadata,
            width=canvas_width,
            height=canvas_height,
            device=self.device
        )

        stage_mask = mask_loss_fn.build_stage_mask(
            painting_plan,
            current_stage
        )

        background_mask = mask_loss_fn.build_semantic_mask(
            painting_plan,
            "background"
        )

        if torch.sum(background_mask) <= 1e-6:
            background_mask = None

        for t in range(num_iter):
            optimizer.zero_grad()

            rendered = self.render(
                canvas_width,
                canvas_height,
                shapes,
                shape_groups,
                seed=t
            )

            image_loss = torch.mean((rendered - target) ** 2)

            total_loss = 0.3 * image_loss

            if use_mask_loss:
                stage_mask_loss = mask_loss_fn.total_mask_loss(
                    rendered=rendered,
                    target=target,
                    stage_mask=stage_mask,
                    rendered_delta=None,
                    background_mask=background_mask,
                    outside_weight=0.5,
                    background_weight=0.5
                )
                total_loss = total_loss + stage_mask_loss
            else:
                stage_mask_loss = torch.tensor(0.0, device=self.device)

            if use_constraint_loss:
                constraint_loss = constraint_loss_fn.total_constraint_loss(
                    shapes,
                    preserve_weight=0.001,
                    move_weight=0.1
                )
                total_loss = total_loss + constraint_loss
            else:
                constraint_loss = torch.tensor(0.0, device=self.device)

            total_loss.backward()
            optimizer.step()

            self.clamp_colors(shape_groups)

            if t % 10 == 0:
                print(
                    f"[Stage {current_stage}] "
                    f"Iter {t:04d} | "
                    f"Total={total_loss.item():.6f} | "
                    f"Image={image_loss.item():.6f} | "
                    f"Mask={stage_mask_loss.item():.6f} | "
                    f"Constraint={constraint_loss.item():.6f}"
                )

        pydiffvg.save_svg(
            output_svg,
            canvas_width,
            canvas_height,
            shapes,
            shape_groups
        )

        print(f"Saved: {output_svg}")
        return output_svg


if __name__ == "__main__":
    optimizer = DiffVGStageOptimizer()

    optimizer.optimize_stage(
        svg_path="initial_painting.svg",
        target_path="input.png",
        painting_plan_path="painting_plan.json",
        metadata_path="svg_metadata.json",
        current_stage=1,
        num_iter=100,
        output_svg="stage1_optimized.svg"
    )

    optimizer.optimize_stage(
        svg_path="stage1_optimized.svg",
        target_path="input.png",
        painting_plan_path="painting_plan.json",
        metadata_path="svg_metadata.json",
        current_stage=2,
        num_iter=100,
        output_svg="stage2_optimized.svg"
    )

    optimizer.optimize_stage(
        svg_path="stage2_optimized.svg",
        target_path="input.png",
        painting_plan_path="painting_plan.json",
        metadata_path="svg_metadata.json",
        current_stage=3,
        num_iter=100,
        output_svg="stage3_optimized.svg"
    )