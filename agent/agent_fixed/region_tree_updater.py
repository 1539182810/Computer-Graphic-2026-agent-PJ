# region_tree_updater.py

import json
from copy import deepcopy
from typing import Any, List


class RegionTreeUpdater:
    def __init__(self):
        pass

    def _clamp01(self, x: Any, default: float = 0.0) -> float:
        try:
            return max(0.0, min(1.0, float(x)))
        except Exception:
            return default

    def normalize_bbox(self, bbox) -> List[float]:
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

    def estimate_patch_count(self, node):
        patch_plan = node.get("patch_plan")
        if isinstance(patch_plan, dict):
            base = int(patch_plan.get("base_patches", 0) or 0)
            detail = int(patch_plan.get("detail_patches", 0) or 0)
            texture = int(patch_plan.get("texture_patches", 0) or 0)
            total = base + detail + texture
            if total > 0:
                return max(1, min(total, 80))

        area = self.bbox_area(node.get("bbox", [0, 0, 1, 1]))
        complexity = float(node.get("visual_complexity", 0.5))
        semantic = node.get("semantic_type", "other")
        base = int(area * 120)
        if semantic in ["texture", "highlight", "shadow"]:
            count = 10 + int(complexity * 60)
        elif semantic == "detail":
            count = 3 + int(complexity * 18)
        else:
            count = base + int(complexity * 35)
        return max(3, min(count, 80))

    def normalize_new_node(self, item):
        bbox = self.normalize_bbox(item.get("bbox", [0.2, 0.2, 0.8, 0.8]))
        layer = item.get("detail_stage", item.get("layer", 3))
        try:
            layer = max(1, min(int(layer), 5))
        except Exception:
            layer = 3
        node = {
            "id": item.get("id"),
            "name": item.get("name", item.get("id")),
            "semantic_type": item.get("semantic_type", "other"),
            "bbox": bbox,
            "area": self.bbox_area(bbox),
            "importance": item.get("importance", 0.5),
            "visual_complexity": item.get("visual_complexity", 0.5),
            "layer": layer,
            "suggested_primitives": item.get("suggested_primitives", [{"type": "path", "priority": 1.0}]),
            "description": item.get("description", ""),
            "patch_plan": item.get("patch_plan", None),
            "patch_count": 1,
            "children": [],
        }
        node["patch_count"] = self.estimate_patch_count(node)
        return node

    def find_node(self, node, target_id):
        if node.get("id") == target_id:
            return node
        for child in node.get("children", []):
            found = self.find_node(child, target_id)
            if found is not None:
                return found
        return None

    def node_exists(self, node, target_id):
        return self.find_node(node, target_id) is not None

    def apply_plan(self, region_tree, stage_plan):
        tree = deepcopy(region_tree)
        root = tree["root"]
        new_nodes = stage_plan.get("new_nodes", [])
        added = 0
        skipped = 0

        for item in new_nodes:
            node_id = item.get("id")
            parent_id = item.get("parent_id") or "root"
            if not node_id:
                skipped += 1
                continue
            if self.node_exists(root, node_id):
                skipped += 1
                continue
            parent = self.find_node(root, parent_id) or root
            new_node = self.normalize_new_node(item)
            parent.setdefault("children", []).append(new_node)
            added += 1

        tree["last_stage_plan"] = {
            "stage": stage_plan.get("stage"),
            "analysis": stage_plan.get("analysis", ""),
            "added": added,
            "skipped": skipped,
        }
        return tree

    def load_tree(self, path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def save_tree(self, tree, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(tree, f, ensure_ascii=False, indent=2)
