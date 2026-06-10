# constraint_loss.py

import torch
import pydiffvg


class ConstraintLoss:

    def __init__(
        self,
        shapes,
        metadata
    ):

        self.metadata = {
            item["shape_index"]: item
            for item in metadata
        }

        self.initial_states = {}

        for i, shape in enumerate(shapes):
            self.initial_states[i] = self.clone_shape_state(shape)

    # ==========================
    # Shape Snapshot
    # ==========================

    def clone_shape_state(self, shape):

        if isinstance(shape, pydiffvg.Path):
            return {
                "type": "path",
                "points": shape.points.detach().clone()
            }

        elif isinstance(shape, pydiffvg.Polygon):
            return {
                "type": "polygon",
                "points": shape.points.detach().clone()
            }

        elif isinstance(shape, pydiffvg.Ellipse):
            return {
                "type": "ellipse",
                "center": shape.center.detach().clone(),
                "radius": shape.radius.detach().clone()
            }

        elif isinstance(shape, pydiffvg.Circle):
            return {
                "type": "circle",
                "center": shape.center.detach().clone(),
                "radius": shape.radius.detach().clone()
            }

        elif isinstance(shape, pydiffvg.Rect):
            return {
                "type": "rect",
                "p_min": shape.p_min.detach().clone(),
                "p_max": shape.p_max.detach().clone()
            }

        return {}

    # ==========================
    # Center
    # ==========================

    def shape_center(self, shape):

        if isinstance(shape, pydiffvg.Path):
            return shape.points.mean(dim=0)

        elif isinstance(shape, pydiffvg.Polygon):
            return shape.points.mean(dim=0)

        elif isinstance(shape, pydiffvg.Circle):
            return shape.center

        elif isinstance(shape, pydiffvg.Ellipse):
            return shape.center

        elif isinstance(shape, pydiffvg.Rect):
            return (shape.p_min + shape.p_max) / 2

        return None

    def initial_center(self, state):

        t = state.get("type")

        if t in ["path", "polygon"]:
            return state["points"].mean(dim=0)

        elif t in ["circle", "ellipse"]:
            return state["center"]

        elif t == "rect":
            return (state["p_min"] + state["p_max"]) / 2

        return None

    # ==========================
    # Device
    # ==========================

    def get_device(self):

        for state in self.initial_states.values():

            if "points" in state:
                return state["points"].device

            if "center" in state:
                return state["center"].device

        return torch.device("cpu")

    # ==========================
    # Metadata Weights
    # ==========================

    def layer_preserve_weight(
        self,
        layer
    ):

        if layer <= 1:
            return 5.0

        elif layer == 2:
            return 3.0

        elif layer == 3:
            return 1.5

        elif layer == 4:
            return 0.5

        return 0.1

    def layer_move_weight(
        self,
        layer
    ):

        if layer <= 1:
            return 3.0

        elif layer == 2:
            return 2.0

        elif layer == 3:
            return 1.0

        return 0.5

    # ==========================
    # Preserve Loss
    # ==========================

    def preserve_loss(
        self,
        shapes
    ):

        device = self.get_device()

        loss = torch.tensor(
            0.0,
            device=device
        )

        for i, shape in enumerate(shapes):

            meta = self.metadata.get(
                i,
                {}
            )

            if not meta.get(
                "preserve",
                False
            ):
                continue

            layer = meta.get(
                "layer",
                5
            )

            weight = self.layer_preserve_weight(
                layer
            )

            init = self.initial_states[i]

            t = init.get("type")

            local_loss = torch.tensor(
                0.0,
                device=device
            )

            if t == "path":

                local_loss += torch.mean(
                    (
                        shape.points
                        - init["points"]
                    ) ** 2
                )

            elif t == "polygon":

                local_loss += torch.mean(
                    (
                        shape.points
                        - init["points"]
                    ) ** 2
                )

            elif t == "ellipse":

                local_loss += torch.mean(
                    (
                        shape.center
                        - init["center"]
                    ) ** 2
                )

                local_loss += torch.mean(
                    (
                        shape.radius
                        - init["radius"]
                    ) ** 2
                )

            elif t == "circle":

                local_loss += torch.mean(
                    (
                        shape.center
                        - init["center"]
                    ) ** 2
                )

                local_loss += torch.mean(
                    (
                        shape.radius
                        - init["radius"]
                    ) ** 2
                )

            elif t == "rect":

                local_loss += torch.mean(
                    (
                        shape.p_min
                        - init["p_min"]
                    ) ** 2
                )

                local_loss += torch.mean(
                    (
                        shape.p_max
                        - init["p_max"]
                    ) ** 2
                )

            loss += weight * local_loss

        return loss

    # ==========================
    # Move Constraint
    # ==========================

    def move_limit_loss(
        self,
        shapes
    ):

        device = self.get_device()

        loss = torch.tensor(
            0.0,
            device=device
        )

        for i, shape in enumerate(shapes):

            meta = self.metadata.get(
                i,
                {}
            )

            max_move = meta.get(
                "max_move",
                None
            )

            if max_move is None:
                continue

            current_center = self.shape_center(
                shape
            )

            init_center = self.initial_center(
                self.initial_states[i]
            )

            if current_center is None:
                continue

            if init_center is None:
                continue

            layer = meta.get(
                "layer",
                5
            )

            weight = self.layer_move_weight(
                layer
            )

            dist = torch.norm(
                current_center
                - init_center
            )

            local_loss = torch.relu(
                dist - max_move
            ) ** 2

            loss += weight * local_loss

        return loss

    # ==========================
    # Total
    # ==========================

    def total_constraint_loss(
        self,
        shapes,
        preserve_weight=0.001,
        move_weight=0.1
    ):

        preserve = self.preserve_loss(
            shapes
        )

        move = self.move_limit_loss(
            shapes
        )

        total = (
            preserve_weight * preserve
            + move_weight * move
        )

        return total