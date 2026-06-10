# region_tree_builder.py

import json
import re
from typing import Any, Dict, List


class RegionTreeBuilder:
    def __init__(self):
        pass

    def _clamp01(self, x: Any, default: float = 0.0) -> float:
        try:
            return max(0.0, min(1.0, float(x)))
        except Exception:
            return default

    def normalize_bbox(self, bbox):
        if not isinstance(bbox, list) or len(bbox) != 4:
            return [0.2, 0.2, 0.8, 0.8]
        x1, y1, x2, y2 = [self._clamp01(v) for v in bbox]
        if x2 <= x1 or y2 <= y1:
            x, y, w, h = [self._clamp01(v) for v in bbox]
            x1, y1, x2, y2 = x, y, self._clamp01(x + w), self._clamp01(y + h)
        if x2 <= x1 or y2 <= y1:
            return [0.2, 0.2, 0.8, 0.8]
        return [x1, y1, x2, y2]

    def bbox_area(self, bbox):
        if bbox is None:
            return 0.0
        x1, y1, x2, y2 = bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    def bbox_contains(self, outer, inner, tolerance=0.02):
        if outer is None or inner is None:
            return False
        ox1, oy1, ox2, oy2 = outer
        ix1, iy1, ix2, iy2 = inner
        return ix1 >= ox1 - tolerance and iy1 >= oy1 - tolerance and ix2 <= ox2 + tolerance and iy2 <= oy2 + tolerance

    def estimate_patch_count(self, obj):
        patch_plan = obj.get("patch_plan")
        if isinstance(patch_plan, dict):
            base = int(patch_plan.get("base_patches", 0) or 0)
            detail = int(patch_plan.get("detail_patches", 0) or 0)
            texture = int(patch_plan.get("texture_patches", 0) or 0)
            total = base + detail + texture
            if total > 0:
                return max(1, min(total, 80))

        bbox = obj.get("bbox", obj.get("approx_bbox", [0, 0, 1, 1]))
        area = self.bbox_area(bbox)
        complexity = float(obj.get("visual_complexity", obj.get("complexity", 0.5)))
        semantic = obj.get("semantic_type", "other")
        base = int(area * 120)

        if semantic in ["background", "sky", "ground"]:
            count = base + int(complexity * 25)
        elif semantic in ["animal", "human", "building", "tree", "other"]:
            count = base + int(complexity * 45)
        elif semantic == "detail":
            count = 3 + int(complexity * 18)
        elif semantic in ["texture", "highlight", "shadow"]:
            count = 10 + int(complexity * 60)
        else:
            count = base + int(complexity * 30)
        return max(3, min(count, 80))

    def _objects_from_vision(self, vision_result: Dict[str, Any]) -> List[Dict[str, Any]]:
        objects = vision_result.get("objects")
        if isinstance(objects, list) and objects:
            return objects
        merged = []
        for key in ["regions", "main_subjects"]:
            items = vision_result.get(key, [])
            if isinstance(items, list):
                merged.extend([x for x in items if isinstance(x, dict)])
        return merged

    def normalize_object(self, obj, index):
        bbox = self.normalize_bbox(obj.get("bbox", obj.get("approx_bbox", [0.2, 0.2, 0.8, 0.8])))
        layer = obj.get("detail_stage", obj.get("suggested_layer", obj.get("layer", 3)))
        try:
            layer = max(1, min(int(layer), 5))
        except Exception:
            layer = 3
        semantic = obj.get("semantic_type", obj.get("semantic_role", "other"))
        raw_id = str(obj.get("id", f"node_{index}"))
        safe_id = re.sub(r"[^a-zA-Z0-9_\-]", "_", raw_id)
        node = {
            "id": safe_id,
            "name": obj.get("name", f"node_{index}"),
            "semantic_type": semantic,
            "bbox": bbox,
            "area": self.bbox_area(bbox),
            "importance": obj.get("importance", 0.5),
            "visual_complexity": obj.get("visual_complexity", obj.get("complexity", 0.5)),
            "layer": layer,
            "suggested_primitives": obj.get("suggested_primitives", [{"type": "path", "priority": 1.0}]),
            "description": obj.get("description", ""),
            "patch_plan": obj.get("patch_plan", None),
            "patch_count": 1,
            "children": [],
        }
        return node

    def build_tree(self, vision_result: Dict[str, Any]):
        raw_objects = self._objects_from_vision(vision_result)
        nodes = [self.normalize_object(obj, i) for i, obj in enumerate(raw_objects)]
        nodes.sort(key=lambda x: x["area"], reverse=True)

        root = {
            "id": "root",
            "name": "Full Image",
            "semantic_type": "root",
            "bbox": [0.0, 0.0, 1.0, 1.0],
            "area": 1.0,
            "importance": 1.0,
            "visual_complexity": 1.0,
            "layer": 0,
            "patch_plan": None,
            "patch_count": 0,
            "children": [],
        }

        for i, node in enumerate(nodes):
            parent = root
            parent_area = 1.1
            for j, candidate in enumerate(nodes):
                if i == j or candidate["area"] <= node["area"]:
                    continue
                if self.bbox_contains(candidate["bbox"], node["bbox"]):
                    if candidate["area"] < parent_area:
                        parent = candidate
                        parent_area = candidate["area"]
            parent.setdefault("children", []).append(node)

        self.assign_patch_counts(root)
        return {
            "scene_summary": vision_result.get("scene_summary", vision_result.get("description", "")),
            "global_style": vision_result.get("global_style", {}),
            "root": root,
        }

    def assign_patch_counts(self, node):
        if node["id"] != "root":
            node["patch_count"] = self.estimate_patch_count(node)
        for child in node.get("children", []):
            self.assign_patch_counts(child)

    def save_tree(self, tree, output_path="region_tree.json"):
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(tree, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    with open("vision_result.json", "r", encoding="utf-8") as f:
        vision_result = json.load(f)
    builder = RegionTreeBuilder()
    tree = builder.build_tree(vision_result)
    builder.save_tree(tree, "region_tree.json")
    print(json.dumps(tree, ensure_ascii=False, indent=2))
