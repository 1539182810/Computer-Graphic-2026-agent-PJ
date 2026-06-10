# svg_metadata_manager.py

import json
from xml.etree import ElementTree as ET


class SVGMetadataManager:
    def __init__(self):
        pass

    def default_max_move(self, layer):
        if layer <= 1:
            return 8.0
        elif layer == 2:
            return 12.0
        elif layer == 3:
            return 20.0
        elif layer == 4:
            return 30.0
        return 40.0

    def default_preserve(self, layer):
        return layer <= 2

    def parse_bbox(self, bbox_text):
        if bbox_text is None:
            return None

        try:
            values = [float(x) for x in bbox_text.split(",")]

            if len(values) != 4:
                return None

            return values

        except Exception:
            return None

    def parse_bool(self, value, default=False):
        if value is None:
            return default

        return value.lower() in ["true", "1", "yes"]

    def extract_metadata(self, svg_path):
        tree = ET.parse(svg_path)

        root = tree.getroot()

        metadata = []

        shape_index = 0

        for elem in root.iter():
            tag = elem.tag.split("}")[-1]

            if tag != "path":
                continue

            layer = int(elem.attrib.get("data-layer", 0))

            bbox = self.parse_bbox(
                elem.attrib.get("data-bbox")
            )

            preserve = self.parse_bool(
                elem.attrib.get("data-preserve"),
                self.default_preserve(layer)
            )

            max_move = float(
                elem.attrib.get(
                    "data-max-move",
                    self.default_max_move(layer)
                )
            )

            item = {
                "shape_index": shape_index,
                "svg_id": elem.attrib.get("id", f"shape_{shape_index}"),
                "shape_type": tag,
                "layer": layer,
                "semantic": elem.attrib.get("data-semantic", "unknown"),
                "bbox": bbox,
                "preserve": preserve,
                "max_move": max_move,
                "generated": self.parse_bool(
                    elem.attrib.get("data-generated"),
                    False
                )
            }

            metadata.append(item)

            shape_index += 1

        return metadata

    def metadata_statistics(self, metadata):
        stats = {
            "total_shapes": len(metadata),
            "layer_distribution": {},
            "semantic_distribution": {}
        }

        for item in metadata:
            layer = str(item["layer"])
            semantic = item["semantic"]

            stats["layer_distribution"][layer] = (
                stats["layer_distribution"].get(layer, 0) + 1
            )

            stats["semantic_distribution"][semantic] = (
                stats["semantic_distribution"].get(semantic, 0) + 1
            )

        return stats

    def save_metadata(self, metadata, output_path):
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

    def save_statistics(self, stats, output_path):
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    manager = SVGMetadataManager()

    metadata = manager.extract_metadata("initial_painting.svg")

    manager.save_metadata(metadata, "svg_metadata.json")

    stats = manager.metadata_statistics(metadata)

    manager.save_statistics(stats, "svg_metadata_stats.json")

    print(json.dumps(stats, ensure_ascii=False, indent=2))