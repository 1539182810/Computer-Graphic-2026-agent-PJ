# svg_draw_video.py

import os
import copy
import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import cairosvg


SVG_NS = "http://www.w3.org/2000/svg"


class SVGDrawVideoMaker:

    def __init__(
        self,
        svg_path,
        output_video="drawing_process.mp4",
        fps=24,
        frames_dir="drawing_frames",
        batch_size=5
    ):
        self.svg_path = svg_path
        self.output_video = output_video
        self.fps = fps
        self.frames_dir = Path(frames_dir)
        self.batch_size = batch_size

        self.frames_dir.mkdir(
            exist_ok=True
        )

    def strip_namespace(self, tag):
        return tag.split("}")[-1]

    def load_svg(self):
        tree = ET.parse(self.svg_path)
        root = tree.getroot()
        return tree, root

    def get_canvas_size(self, root):
        width = root.attrib.get("width", "512")
        height = root.attrib.get("height", "512")

        width = int(float(str(width).replace("px", "")))
        height = int(float(str(height).replace("px", "")))

        return width, height

    def collect_paths_in_order(self, root):
        paths = []

        for elem in root.iter():
            tag = self.strip_namespace(elem.tag)

            if tag == "path":
                paths.append(elem)

        return paths

    def create_empty_svg_root(self, original_root):
        new_root = ET.Element(original_root.tag, original_root.attrib)

        return new_root

    def copy_defs_or_style(self, original_root, new_root):
        for child in list(original_root):
            tag = self.strip_namespace(child.tag)

            if tag in ["defs", "style"]:
                new_root.append(copy.deepcopy(child))

    def render_svg_root_to_png(self, root, png_path):
        svg_bytes = ET.tostring(
            root,
            encoding="utf-8",
            xml_declaration=True
        )

        cairosvg.svg2png(
            bytestring=svg_bytes,
            write_to=str(png_path)
        )

    def build_video(self, frame_paths, width, height):
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(
            self.output_video,
            fourcc,
            self.fps,
            (width, height)
        )

        for frame_path in frame_paths:
            img = cv2.imread(str(frame_path))

            if img is None:
                continue

            if img.shape[1] != width or img.shape[0] != height:
                img = cv2.resize(
                    img,
                    (width, height)
                )

            writer.write(img)

        writer.release()

    def make_video(self):
        tree, root = self.load_svg()

        width, height = self.get_canvas_size(root)

        paths = self.collect_paths_in_order(root)

        print(f"Total paths: {len(paths)}")
        print(f"Canvas: {width} x {height}")

        frame_paths = []

        current_root = self.create_empty_svg_root(root)
        self.copy_defs_or_style(root, current_root)

        frame_id = 0

        for i in range(0, len(paths), self.batch_size):
            batch = paths[i:i + self.batch_size]

            for path in batch:
                current_root.append(
                    copy.deepcopy(path)
                )

            png_path = self.frames_dir / f"frame_{frame_id:05d}.png"

            self.render_svg_root_to_png(
                current_root,
                png_path
            )

            frame_paths.append(
                png_path
            )

            frame_id += 1

            if frame_id % 20 == 0:
                print(f"Rendered frame {frame_id}")

        # 最后一帧多停留 1 秒
        if frame_paths:
            hold_count = self.fps
            last_frame = frame_paths[-1]

            for _ in range(hold_count):
                frame_paths.append(last_frame)

        self.build_video(
            frame_paths,
            width,
            height
        )

        print(f"Saved video: {self.output_video}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "svg",
        help="input svg path"
    )

    parser.add_argument(
        "--output",
        default="drawing_process.mp4"
    )

    parser.add_argument(
        "--fps",
        type=int,
        default=24
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=5,
        help="how many paths to add per frame"
    )

    parser.add_argument(
        "--frames_dir",
        default="drawing_frames"
    )

    args = parser.parse_args()

    maker = SVGDrawVideoMaker(
        svg_path=args.svg,
        output_video=args.output,
        fps=args.fps,
        batch_size=args.batch_size,
        frames_dir=args.frames_dir
    )

    maker.make_video()