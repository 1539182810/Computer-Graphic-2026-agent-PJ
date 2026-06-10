# painting_planner.py

import json
from pathlib import Path
from typing import Any, Dict, List


class PaintingPlanner:
    def __init__(self):
        self.layer_templates = {
            1: {"name": "background_blocking", "description": "天空、地面、大色块背景", "freeze_after_stage": True, "max_move": 0.02, "objects": []},
            2: {"name": "main_structure", "description": "主体大结构", "freeze_after_stage": True, "max_move": 0.03, "objects": []},
            3: {"name": "secondary_structure", "description": "中等结构", "freeze_after_stage": True, "max_move": 0.04, "objects": []},
            4: {"name": "details", "description": "五官、边缘线、局部细节", "freeze_after_stage": False, "max_move": 0.06, "objects": []},
            5: {"name": "brush_texture", "description": "笔触、高光、阴影、纹理", "freeze_after_stage": False, "max_move": 0.10, "objects": []},
        }

    def _clamp01(self, x: Any, default: float = 0.0) -> float:
        try:
            return max(0.0, min(1.0, float(x)))
        except Exception:
            return default

    def _normalize_bbox(self, bbox: Any) -> List[float]:
        if not isinstance(bbox, list) or len(bbox) != 4:
            return [0.2, 0.2, 0.8, 0.8]
        x1, y1, x2, y2 = [self._clamp01(v) for v in bbox]
        if x2 <= x1 or y2 <= y1:
            x, y, w, h = [self._clamp01(v) for v in bbox]
            x1, y1, x2, y2 = x, y, self._clamp01(x + w), self._clamp01(y + h)
        if x2 <= x1 or y2 <= y1:
            return [0.2, 0.2, 0.8, 0.8]
        return [x1, y1, x2, y2]

    def _select_best_primitive(self, primitive_candidates):
        if not isinstance(primitive_candidates, list) or not primitive_candidates:
            return {"type": "path", "priority": 1.0}
        primitive_candidates = [p for p in primitive_candidates if isinstance(p, dict)]
        if not primitive_candidates:
            return {"type": "path", "priority": 1.0}
        return sorted(primitive_candidates, key=lambda x: x.get("priority", 0), reverse=True)[0]

    def _objects_from_vision(self, vision_result: Dict[str, Any]) -> List[Dict[str, Any]]:
        objects = vision_result.get("objects")
        if isinstance(objects, list) and objects:
            return objects

        converted = []
        for key in ["regions", "main_subjects"]:
            items = vision_result.get(key, [])
            if not isinstance(items, list):
                continue
            for i, item in enumerate(items):
                if not isinstance(item, dict):
                    continue
                converted.append({
                    "id": item.get("id", f"{key}_{i}"),
                    "name": item.get("name", f"{key}_{i}"),
                    "semantic_type": item.get("semantic_type", item.get("semantic_role", "other")),
                    "importance": item.get("importance", 0.5),
                    "visual_complexity": item.get("visual_complexity", item.get("complexity", 0.5)),
                    "bbox": item.get("bbox", item.get("approx_bbox", [0.2, 0.2, 0.8, 0.8])),
                    "approx_bbox": item.get("bbox", item.get("approx_bbox", [0.2, 0.2, 0.8, 0.8])),
                    "description": item.get("description", ""),
                    "detail_stage": item.get("detail_stage", item.get("suggested_layer", 3)),
                    "suggested_primitives": item.get("suggested_primitives", [{"type": "path", "priority": 1.0}]),
                    "patch_plan": item.get("patch_plan"),
                    "optimization_hint": item.get("optimization_hint", {}),
                })
        return converted

    def build_plan(self, vision_result: dict):
        objects = self._objects_from_vision(vision_result)
        layers = {stage: {**config, "objects": []} for stage, config in self.layer_templates.items()}

        for obj in objects:
            try:
                detail_stage = int(obj.get("detail_stage", obj.get("suggested_layer", 3)))
            except Exception:
                detail_stage = 3
            layer_id = max(1, min(detail_stage, 5))

            primitive_candidates = obj.get("suggested_primitives", [])
            best_primitive = self._select_best_primitive(primitive_candidates)
            optimization_hint = obj.get("optimization_hint", {}) or {}
            bbox = self._normalize_bbox(obj.get("bbox", obj.get("approx_bbox")))

            planned_obj = {
                "id": obj.get("id", f"object_{len(layers[layer_id]['objects'])}"),
                "name": obj.get("name", "unknown"),
                "semantic_type": obj.get("semantic_type", "other"),
                "importance": obj.get("importance", 0.5),
                "visual_complexity": obj.get("visual_complexity", obj.get("complexity", 0.5)),
                "bbox": bbox,
                "description": obj.get("description", ""),
                "selected_primitive": best_primitive,
                "primitive_candidates": primitive_candidates,
                "detail_stage": layer_id,
                "optimization": {
                    "allow_geometry_update": layer_id >= 3,
                    "allow_color_update": True,
                    "freeze_after_stage": optimization_hint.get("freeze_after_stage", layer_id <= 2),
                    "allow_large_deformation": optimization_hint.get("allow_large_deformation", False),
                    "max_move": optimization_hint.get("max_move_ratio", layers[layer_id]["max_move"]),
                    "preserve_shape": layer_id <= 2,
                },
            }
            layers[layer_id]["objects"].append(planned_obj)

        total_objects = sum(len(layer["objects"]) for layer in layers.values())
        return {
            "scene_summary": vision_result.get("scene_summary", vision_result.get("description", "")),
            "global_style": vision_result.get("global_style", {}),
            "constraints": vision_result.get("constraints", {}),
            "statistics": {
                "total_objects": total_objects,
                "layer_distribution": {str(stage): len(layer["objects"]) for stage, layer in layers.items()},
            },
            "strategy": {
                "painting_mode": "progressive_layered_vector_painting",
                "rule": "early layers build composition, later layers add details",
                "use_freeze": True,
                "use_preserve_loss": True,
                "use_region_constraint": True,
                "use_mask_loss": True,
                "use_add_primitive": True,
            },
            "layers": [{"stage": stage, **layer} for stage, layer in layers.items()],
        }

    def save_plan(self, plan: dict, output_path: str):
        output_path = Path(output_path)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(plan, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    with open("vision_result.json", "r", encoding="utf-8") as f:
        vision_result = json.load(f)
    planner = PaintingPlanner()
    plan = planner.build_plan(vision_result)
    planner.save_plan(plan, "painting_plan.json")
    print(json.dumps(plan, ensure_ascii=False, indent=2))
