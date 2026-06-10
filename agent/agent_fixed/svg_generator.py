# svg_generator.py

import json
import random
import math


class SVGGenerator:
    def __init__(self, width=512, height=512, seed=42):
        self.width = width
        self.height = height
        random.seed(seed)

    def rel_bbox_to_abs(self, bbox):
        x1, y1, x2, y2 = bbox
        return [
            x1 * self.width,
            y1 * self.height,
            x2 * self.width,
            y2 * self.height
        ]

    def clamp_bbox(self, bbox):
        x1, y1, x2, y2 = bbox
        return [
            max(0.0, min(1.0, x1)),
            max(0.0, min(1.0, y1)),
            max(0.0, min(1.0, x2)),
            max(0.0, min(1.0, y2))
        ]

    def bbox_center_size(self, bbox):
        x1, y1, x2, y2 = self.rel_bbox_to_abs(bbox)
        return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1

    def default_color(self, semantic):
        colors = {
            "sky": "#AFCBE3",
            "ground": "#6B9E45",
            "background": "#2E4A22",
            "animal": "#A86A3A",
            "human": "#8A5A44",
            "building": "#A06B4F",
            "tree": "#53733D",
            "shadow": "#3A2A20",
            "highlight": "#D9A06A",
            "texture": "#7A4A2A",
            "detail": "#111111",
            "other": "#8A5A3A"
        }
        return colors.get(semantic, "#777777")

    def get_object_primitive_count(self, obj):
        semantic = obj.get("semantic_type", "other")
        complexity = float(obj.get("visual_complexity", 0.5))

        if semantic in ["background", "sky", "ground"]:
            return 3

        if semantic in ["animal", "human", "building"]:
            return int(8 + complexity * 18)

        if semantic in ["detail"]:
            return int(3 + complexity * 8)

        if semantic in ["texture", "highlight", "shadow"]:
            return int(15 + complexity * 45)

        return int(5 + complexity * 15)

    def get_base_primitive_type(self, obj):
        selected = obj.get("selected_primitive", {"type": "path"})
        primitive = selected.get("type", "path")

        semantic = obj.get("semantic_type", "other")

        if semantic in ["texture", "highlight", "shadow"]:
            return random.choice(["stroke", "path", "stroke"])

        if primitive in ["rect", "ellipse", "circle", "polygon", "path", "stroke"]:
            return primitive

        return "path"

    def jitter_bbox(self, bbox, k, total, semantic):
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1

        if total <= 1:
            return bbox

        if semantic in ["texture", "highlight", "shadow"]:
            scale = random.uniform(0.08, 0.35)
            cx = random.uniform(x1, x2)
            cy = random.uniform(y1, y2)
        elif semantic in ["detail"]:
            scale = random.uniform(0.35, 0.8)
            cx = (x1 + x2) / 2 + random.uniform(-0.15, 0.15) * w
            cy = (y1 + y2) / 2 + random.uniform(-0.15, 0.15) * h
        else:
            scale = random.uniform(0.55, 1.05)
            cx = (x1 + x2) / 2 + random.uniform(-0.12, 0.12) * w
            cy = (y1 + y2) / 2 + random.uniform(-0.12, 0.12) * h

        nw = w * scale
        nh = h * scale

        return self.clamp_bbox([
            cx - nw / 2,
            cy - nh / 2,
            cx + nw / 2,
            cy + nh / 2
        ])

    def make_common_meta(self, obj, stage, bbox, obj_id):
        semantic = obj.get("semantic_type", "other")
        optimization = obj.get("optimization", {})

        bbox_str = ",".join(map(str, bbox))
        preserve = str(optimization.get("preserve_shape", False)).lower()
        max_move = str(optimization.get("max_move", 0.05))

        return f'''
id="{obj_id}"
data-layer="{stage}"
data-semantic="{semantic}"
data-bbox="{bbox_str}"
data-preserve="{preserve}"
data-max-move="{max_move}"
'''

    def make_rect(self, obj, stage, bbox, obj_id):
        semantic = obj.get("semantic_type", "other")
        x1, y1, x2, y2 = self.rel_bbox_to_abs(bbox)
        fill = self.default_color(semantic)
        meta = self.make_common_meta(obj, stage, bbox, obj_id)

        return f'''
<rect
{meta}
x="{x1:.2f}"
y="{y1:.2f}"
width="{x2 - x1:.2f}"
height="{y2 - y1:.2f}"
fill="{fill}"
opacity="0.85"
/>
'''

    def make_ellipse(self, obj, stage, bbox, obj_id):
        semantic = obj.get("semantic_type", "other")
        cx, cy, w, h = self.bbox_center_size(bbox)
        fill = self.default_color(semantic)
        meta = self.make_common_meta(obj, stage, bbox, obj_id)

        return f'''
<ellipse
{meta}
cx="{cx:.2f}"
cy="{cy:.2f}"
rx="{w / 2:.2f}"
ry="{h / 2:.2f}"
fill="{fill}"
opacity="0.82"
/>
'''

    def make_polygon(self, obj, stage, bbox, obj_id):
        semantic = obj.get("semantic_type", "other")
        x1, y1, x2, y2 = self.rel_bbox_to_abs(bbox)
        cx = (x1 + x2) / 2
        fill = self.default_color(semantic)
        meta = self.make_common_meta(obj, stage, bbox, obj_id)

        points = f"{cx:.2f},{y1:.2f} {x2:.2f},{y2:.2f} {x1:.2f},{y2:.2f}"

        return f'''
<polygon
{meta}
points="{points}"
fill="{fill}"
opacity="0.8"
/>
'''

    def make_path(self, obj, stage, bbox, obj_id):
        semantic = obj.get("semantic_type", "other")
        x1, y1, x2, y2 = self.rel_bbox_to_abs(bbox)
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        fill = self.default_color(semantic)
        meta = self.make_common_meta(obj, stage, bbox, obj_id)

        dx = (x2 - x1) * random.uniform(-0.15, 0.15)
        dy = (y2 - y1) * random.uniform(-0.15, 0.15)

        d = (
            f"M {x1:.2f} {cy:.2f} "
            f"C {x1 + dx:.2f} {y1 + dy:.2f}, "
            f"{x2 - dx:.2f} {y1 - dy:.2f}, "
            f"{x2:.2f} {cy:.2f} "
            f"C {x2 + dx:.2f} {y2 + dy:.2f}, "
            f"{x1 - dx:.2f} {y2 - dy:.2f}, "
            f"{x1:.2f} {cy:.2f} Z"
        )

        return f'''
<path
{meta}
d="{d}"
fill="{fill}"
opacity="0.78"
/>
'''

    def make_stroke(self, obj, stage, bbox, obj_id):
        semantic = obj.get("semantic_type", "other")
        x1, y1, x2, y2 = self.rel_bbox_to_abs(bbox)
        stroke = self.default_color(semantic)
        meta = self.make_common_meta(obj, stage, bbox, obj_id)

        sx = random.uniform(x1, x2)
        sy = random.uniform(y1, y2)
        length = random.uniform(8, 35)
        angle = random.uniform(-math.pi, math.pi)

        ex = sx + math.cos(angle) * length
        ey = sy + math.sin(angle) * length

        width = random.uniform(1.0, 3.5)

        d = f"M {sx:.2f} {sy:.2f} C {(sx+ex)/2:.2f} {sy-5:.2f}, {(sx+ex)/2:.2f} {ey+5:.2f}, {ex:.2f} {ey:.2f}"

        return f'''
<path
{meta}
d="{d}"
fill="none"
stroke="{stroke}"
stroke-width="{width:.2f}"
stroke-linecap="round"
opacity="0.65"
/>
'''

    def make_primitive_variant(self, obj, stage, k, total):
        base_bbox = obj.get("bbox", [0.2, 0.2, 0.8, 0.8])
        semantic = obj.get("semantic_type", "other")

        bbox = self.jitter_bbox(base_bbox, k, total, semantic)

        obj_id = obj.get("id", "object")
        variant_id = f"{obj_id}_{k}"

        primitive_type = self.get_base_primitive_type(obj)

        if primitive_type == "rect":
            return self.make_rect(obj, stage, bbox, variant_id)

        if primitive_type in ["ellipse", "circle"]:
            return self.make_ellipse(obj, stage, bbox, variant_id)

        if primitive_type == "polygon":
            return self.make_polygon(obj, stage, bbox, variant_id)

        if primitive_type == "stroke":
            return self.make_stroke(obj, stage, bbox, variant_id)

        return self.make_path(obj, stage, bbox, variant_id)

    def generate(self, painting_plan):
        svg_parts = []

        svg_parts.append(
            f'''
<svg
width="{self.width}"
height="{self.height}"
viewBox="0 0 {self.width} {self.height}"
xmlns="http://www.w3.org/2000/svg">
'''
        )

        svg_parts.append(
            f'''
<rect
id="canvas_background"
data-layer="0"
data-semantic="canvas"
data-bbox="0,0,1,1"
data-preserve="true"
data-max-move="0"
x="0"
y="0"
width="{self.width}"
height="{self.height}"
fill="#F5F0E8"
/>
'''
        )

        for layer in painting_plan["layers"]:
            stage = layer["stage"]
            name = layer["name"]

            svg_parts.append(f'\n<g id="layer_{stage}_{name}">\n')

            objects = sorted(
                layer.get("objects", []),
                key=lambda x: x.get("importance", 0),
                reverse=True
            )

            for obj in objects:
                count = self.get_object_primitive_count(obj)

                for k in range(count):
                    svg_parts.append(
                        self.make_primitive_variant(
                            obj,
                            stage,
                            k,
                            count
                        )
                    )

            svg_parts.append("</g>")

        svg_parts.append("</svg>")
        return "\n".join(svg_parts)

    def save_svg(self, svg_code, output_path):
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(svg_code)


if __name__ == "__main__":
    with open("painting_plan.json", "r", encoding="utf-8") as f:
        painting_plan = json.load(f)

    generator = SVGGenerator(width=512, height=512)
    svg_code = generator.generate(painting_plan)

    generator.save_svg(svg_code, "initial_painting.svg")

    print("Saved: initial_painting.svg")