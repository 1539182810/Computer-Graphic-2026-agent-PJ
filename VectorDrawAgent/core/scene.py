from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class DrawingStep:
    """Human-readable drawing instruction attached to one SVG element."""

    element_id: str
    order: int
    text: str
    role: str = "shape"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "element_id": self.element_id,
            "order": self.order,
            "role": self.role,
            "text": self.text,
        }


@dataclass
class VectorScene:
    canvas_width: int
    canvas_height: int
    shapes: List[Any]
    shape_groups: List[Any]
    drawing_steps: List[DrawingStep] = field(default_factory=list)
    source: Optional[str] = None

    def validate(self) -> None:
        if len(self.shapes) != len(self.shape_groups):
            raise ValueError("MVP expects one shape group per shape.")
        if len(self.drawing_steps) != len(self.shapes):
            raise ValueError("Every SVG element must have one drawing_step.")
