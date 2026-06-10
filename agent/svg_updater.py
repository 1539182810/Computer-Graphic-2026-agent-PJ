# svg_updater.py

import json
from xml.etree import ElementTree as ET


SVG_NS = "http://www.w3.org/2000/svg"


class SVGUpdater:
    def __init__(self, width=512, height=512):
        self.width = width
        self.height = height

    def color_for_semantic(self, semantic):
        colors = {
            "structure_patch": "#8A6A55",
            "secondary_patch": "#5F5F5F",
            "brush_stroke": "#2F2F2F",
            "shadow": "#404040",
            "highlight": "#E0E0E0",
            "detail": "#3A3A3A",
            "texture": "#7A4A2A",
        }
        return colors.get(semantic, "#666666")

    def proposal_to_svg_element(self, proposal):
        bbox = proposal["bbox"]

        x1 = bbox[0] * self.width
        y1 = bbox[1] * self.height
        x2 = bbox[2] * self.width
        y2 = bbox[3] * self.height

        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        elem_id = proposal["id"]
        layer = str(proposal.get("layer", 5))
        semantic = proposal.get("semantic", "detail")
        bbox_str = ",".join(str(v) for v in bbox)

        fill = self.color_for_semantic(semantic)
        opacity = str(proposal.get("opacity", 0.65))

        d = (
            f"M {x1:.2f} {cy:.2f} "
            f"C {x1:.2f} {y1:.2f}, "
            f"{x2:.2f} {y1:.2f}, "
            f"{x2:.2f} {cy:.2f} "
            f"C {x2:.2f} {y2:.2f}, "
            f"{x1:.2f} {y2:.2f}, "
            f"{x1:.2f} {cy:.2f} Z"
        )

        elem = ET.Element("path")

        elem.set("d", d)
        elem.set("fill", fill)
        elem.set("opacity", opacity)

        elem.set("id", elem_id)
        elem.set("data-layer", layer)
        elem.set("data-semantic", semantic)
        elem.set("data-bbox", bbox_str)
        elem.set("data-generated", "true")
        elem.set("data-preserve", "false")
        elem.set("data-max-move", str(proposal.get("max_move", 50.0)))

        return elem

    def find_or_create_layer_group(self, root, layer):
        group_id = f"layer_{layer}"

        for child in root:
            if child.tag.endswith("g") and child.attrib.get("id") == group_id:
                return child

        group = ET.Element("g")
        group.set("id", group_id)
        root.append(group)

        return group

    def append_proposals(self, svg_path, proposals, output_svg):
        ET.register_namespace("", SVG_NS)

        tree = ET.parse(svg_path)
        root = tree.getroot()

        for proposal in proposals:
            layer = proposal.get("layer", 5)

            group = self.find_or_create_layer_group(
                root,
                layer
            )

            elem = self.proposal_to_svg_element(
                proposal
            )

            group.append(elem)

        tree.write(output_svg, encoding="utf-8", xml_declaration=True)

        print(f"Saved updated SVG: {output_svg}")

    def export_added_shapes(self, proposals, output_json):
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(proposals, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    with open("proposals_stage3.json", "r", encoding="utf-8") as f:
        proposals = json.load(f)

    updater = SVGUpdater()

    updater.append_proposals(
        svg_path="stage2_optimized.svg",
        proposals=proposals,
        output_svg="stage3_with_proposals.svg"
    )

    updater.export_added_shapes(
        proposals,
        "stage3_added_shapes.json"
    )