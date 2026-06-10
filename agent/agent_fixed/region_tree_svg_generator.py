# region_tree_svg_generator.py

import json
import random


class RegionTreeSVGGenerator:
    def __init__(self, width, height, seed=42):
        self.width = width
        self.height = height
        random.seed(seed)

    def rel_to_abs(self, bbox):
        x1, y1, x2, y2 = bbox
        return [
            x1 * self.width,
            y1 * self.height,
            x2 * self.width,
            y2 * self.height
        ]

    def color_for_semantic(self, semantic):
        colors = {
            "background": "#2e4a22",
            "sky": "#9dbbd9",
            "ground": "#6b9e45",
            "animal": "#a86a3a",
            "human": "#8a5a44",
            "building": "#a06b4f",
            "tree": "#53733d",
            "detail": "#111111",
            "shadow": "#3a2a20",
            "highlight": "#d9a06a",
            "texture": "#7a4a2a",
            "other": "#8a5a3a",
            "canvas": "#f5f0e8"
        }
        return colors.get(semantic, "#777777")

    def jitter_color(self, hex_color, amount=25):
        hex_color = hex_color.lstrip("#")

        r = int(hex_color[0:2], 16)
        g = int(hex_color[2:4], 16)
        b = int(hex_color[4:6], 16)

        r = max(0, min(255, r + random.randint(-amount, amount)))
        g = max(0, min(255, g + random.randint(-amount, amount)))
        b = max(0, min(255, b + random.randint(-amount, amount)))

        return f"#{r:02x}{g:02x}{b:02x}"

    def random_sub_bbox(self, bbox, semantic):
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1

        if semantic in ["texture", "highlight", "shadow"]:
            scale = random.uniform(0.05, 0.22)
        elif semantic == "detail":
            scale = random.uniform(0.18, 0.5)
        else:
            scale = random.uniform(0.22, 0.78)

        cx = random.uniform(x1, x2)
        cy = random.uniform(y1, y2)

        nw = w * scale
        nh = h * scale

        return [
            max(0.0, cx - nw / 2),
            max(0.0, cy - nh / 2),
            min(1.0, cx + nw / 2),
            min(1.0, cy + nh / 2)
        ]

    def make_meta(self, node, layer, bbox, shape_id):
        bbox_str = ",".join(str(v) for v in bbox)
        preserve = "true" if layer <= 2 else "false"
        max_move = 0.01 if layer <= 1 else 0.03 if layer == 2 else 0.08

        return f'''
id="{shape_id}"
data-layer="{layer}"
data-semantic="{node.get("semantic_type", "other")}"
data-bbox="{bbox_str}"
data-preserve="{preserve}"
data-max-move="{max_move}"
'''

    def make_blob_path(self, node, bbox, layer, shape_id):
        x1, y1, x2, y2 = self.rel_to_abs(bbox)

        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        dx1 = (x2 - x1) * random.uniform(-0.25, 0.25)
        dy1 = (y2 - y1) * random.uniform(-0.25, 0.25)
        dx2 = (x2 - x1) * random.uniform(-0.25, 0.25)
        dy2 = (y2 - y1) * random.uniform(-0.25, 0.25)

        color = self.jitter_color(
            self.color_for_semantic(node.get("semantic_type", "other")),
            amount=35
        )

        meta = self.make_meta(node, layer, bbox, shape_id)

        d = (
            f"M {x1:.2f} {cy:.2f} "
            f"C {x1 + dx1:.2f} {y1 + dy1:.2f}, "
            f"{cx:.2f} {y1 - dy1:.2f}, "
            f"{x2:.2f} {cy:.2f} "
            f"C {x2 + dx2:.2f} {y2 + dy2:.2f}, "
            f"{cx:.2f} {y2 - dy2:.2f}, "
            f"{x1:.2f} {cy:.2f} Z"
        )

        return f'''
<path
{meta}
d="{d}"
fill="{color}"
opacity="0.72"
/>
'''

    def make_canvas_path(self):
        return f'''
<path
id="canvas_background"
data-layer="0"
data-semantic="canvas"
data-bbox="0,0,1,1"
data-preserve="true"
data-max-move="0"
d="M 0 0 L {self.width} 0 L {self.width} {self.height} L 0 {self.height} Z"
fill="#f5f0e8"
opacity="1.0"
/>
'''

    def choose_shape(self, node, bbox, layer, shape_id):
        return self.make_blob_path(node, bbox, layer, shape_id)

    def render_node(self, node, svg_parts):
        if node["id"] == "root":
            for child in node.get("children", []):
                self.render_node(child, svg_parts)
            return

        layer = int(node.get("layer", 3))
        bbox = node.get("bbox", [0, 0, 1, 1])
        patch_count = int(node.get("patch_count", 1))

        svg_parts.append(f'\n<g id="node_{node["id"]}_layer_{layer}">\n')

        base_id = f'{node["id"]}_base'
        svg_parts.append(
            self.make_blob_path(node, bbox, layer, base_id)
        )

        for i in range(patch_count):
            sub_bbox = self.random_sub_bbox(
                bbox,
                node.get("semantic_type", "other")
            )

            shape_id = f'{node["id"]}_patch_{i}'

            svg_parts.append(
                self.choose_shape(node, sub_bbox, layer, shape_id)
            )

        children = sorted(
            node.get("children", []),
            key=lambda x: x.get("area", 0),
            reverse=True
        )

        for child in children:
            self.render_node(child, svg_parts)

        svg_parts.append("</g>\n")

    def generate(self, region_tree):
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

        svg_parts.append(self.make_canvas_path())

        self.render_node(region_tree["root"], svg_parts)

        svg_parts.append("</svg>")

        return "\n".join(svg_parts)

    def save_svg(self, svg_code, output_path):
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(svg_code)


if __name__ == "__main__":
    with open("region_tree.json", "r", encoding="utf-8") as f:
        region_tree = json.load(f)

    generator = RegionTreeSVGGenerator(width=512, height=512)

    svg = generator.generate(region_tree)

    generator.save_svg(svg, "stage0_initial.svg")

    print("Saved: stage0_initial.svg")