# vision_analyzer.py

import os
import re
import json
import base64
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import OpenAI


class VisionAnalyzer:
    def __init__(self, model: str = "qwen-vl-plus"):
        self.client = OpenAI(
            api_key = "sk-c8762131ac5243af8d22d583f5ff6bae",
            base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
        self.model = model

    def _image_to_base64(self, image_path: str) -> str:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def _guess_mime_type(self, image_path: str) -> str:
        suffix = Path(image_path).suffix.lower()
        if suffix in [".jpg", ".jpeg"]:
            return "image/jpeg"
        if suffix == ".webp":
            return "image/webp"
        return "image/png"

    def _safe_json_loads(self, text: str) -> Dict[str, Any]:
        if not isinstance(text, str):
            raise TypeError(f"LLM output must be str, got {type(text)}")

        raw_text = text
        text = text.strip()

        text = re.sub(r"^```json\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"^```\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start:end + 1]

        text = re.sub(r"//.*", "", text)
        text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
        text = re.sub(r",\s*([}\]])", r"\1", text)

        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            print("\n========== RAW LLM OUTPUT ==========")
            print(raw_text)
            print("========== CLEANED JSON TEXT ==========")
            print(text)
            print("========== JSON ERROR ==========")
            print(e)
            print("======================================\n")
            raise

    def _default_result(self) -> Dict[str, Any]:
        return {
            "scene_type": "unknown",
            "scene_summary": "",
            "description": "",
            "canvas": {"width": 512, "height": 512},
            "global_style": {
                "color_style": "unknown",
                "lighting": "unknown",
                "background": "unknown",
                "canvas_color": "#f5f0e8",
                "background_color": "#f5f0e8",
            },
            "objects": [],
            "main_subjects": [],
            "regions": [],
            "stages": [],
            "constraints": {},
        }

    def _build_prompt(self) -> str:
        return """
You are the vision analysis module of a progressive SVG painting agent.

Analyze the image and output a structured vector drawing plan.
The most important requirement: colors must come from your visual observation of the image.
Do not use semantic preset colors such as "dog is brown", "sky is blue", "grass is green" unless those colors are actually visible in the image.

Return JSON using this schema:

{
  "scene_type": "animal / portrait / landscape / object / other",
  "scene_summary": "brief image summary",
  "description": "brief image description",
  "canvas": {
    "width": 512,
    "height": 512
  },
  "global_style": {
    "color_style": "flat / realistic / watercolor / cartoon / unknown",
    "lighting": "soft / strong / unknown",
    "background": "simple / complex / transparent / unknown",
    "canvas_color": "#RRGGBB",
    "background_color": "#RRGGBB"
  },
  "objects": [
    {
      "id": "stable_unique_region_id",
      "name": "region name",
      "semantic_type": "background / sky / ground / animal / human / building / tree / detail / shadow / highlight / texture / other",
      "detail_stage": 1,
      "bbox": [x1, y1, x2, y2],
      "approx_bbox": [x1, y1, x2, y2],
      "area_ratio": 0.0,
      "importance": 0.0,
      "visual_complexity": 0.0,
      "description": "what this region represents",
      "dominant_color": "#RRGGBB",
      "color_palette": ["#RRGGBB", "#RRGGBB", "#RRGGBB"],
      "color_strategy": {
        "base": "#RRGGBB",
        "shadow": "#RRGGBB",
        "highlight": "#RRGGBB",
        "texture": "#RRGGBB"
      },
      "suggested_primitives": [
        {"type": "path", "priority": 1.0}
      ],
      "patch_plan": {
        "base_patches": 0,
        "detail_patches": 0,
        "texture_patches": 0
      },
      "optimization_hint": {
        "freeze_after_stage": false,
        "allow_large_deformation": false,
        "max_move_ratio": 0.05
      }
    }
  ],
  "stages": [
    {
      "stage": 1,
      "name": "large composition",
      "goal": "draw large silhouettes and large color blocks",
      "target_regions": [],
      "primitive_budget": 0
    }
  ],
  "constraints": {}
}

Rules:
- bbox and approx_bbox must be [x1, y1, x2, y2], normalized to 0-1.
- x2 must be greater than x1; y2 must be greater than y1.
- Every object must include dominant_color, color_palette, and color_strategy.
- color_palette should be observed from the image region itself.
- Use accurate local colors: white dog should be white/cream/gray, black eye should be black, gray wall should be gray, etc.
- If a region has little color variation, color_palette may contain close variations of the same observed color.
- Do not invent highly saturated colors unless visible in the image.
- detail_stage should be 1 to 5.
- Large background/main silhouette usually stage 1 or 2.
- Medium structures usually stage 3.
- Small details, shadows, highlights, texture usually stage 4 or 5.
- suggested_primitives should only use: "path", "ellipse", "circle", "polygon", "rect".
- Prefer "path" for organic shapes.
- Avoid too many meaningless nodes. Split only semantically meaningful regions.

IMPORTANT:
You must output ONLY valid JSON.
Do not output Markdown.
Do not wrap JSON in ```json.
All object keys and string values must use double quotes.
Do not use comments or trailing commas.
Do not output explanation outside JSON.
"""

    def _call_llm(self, image_path: str, prompt: str) -> str:
        image_base64 = self._image_to_base64(image_path)
        mime = self._guess_mime_type(image_path)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{mime};base64,{image_base64}"
                            },
                        },
                    ],
                }
            ],
        )
        return response.choices[0].message.content

    def _is_hex_color(self, value: Any) -> bool:
        return isinstance(value, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", value) is not None

    def _clamp01(self, value: Any, default: float = 0.0) -> float:
        try:
            return max(0.0, min(1.0, float(value)))
        except Exception:
            return default

    def _normalize_bbox(self, bbox: Any) -> List[float]:
        if not isinstance(bbox, list) or len(bbox) != 4:
            return [0.0, 0.0, 1.0, 1.0]

        x1, y1, x2, y2 = [self._clamp01(v) for v in bbox]

        # 兼容模型偶尔输出 [x, y, w, h] 的情况。
        if x2 <= x1 or y2 <= y1:
            x2 = self._clamp01(x1 + max(0.01, x2))
            y2 = self._clamp01(y1 + max(0.01, y2))

        if x2 <= x1:
            x1, x2 = 0.0, 1.0
        if y2 <= y1:
            y1, y2 = 0.0, 1.0

        return [x1, y1, x2, y2]

    def _normalize_palette(self, obj: Dict[str, Any]) -> List[str]:
        palette = obj.get("color_palette", [])
        if not isinstance(palette, list):
            palette = []

        palette = [c for c in palette if self._is_hex_color(c)]

        dominant = obj.get("dominant_color") or obj.get("color_hint")
        if self._is_hex_color(dominant) and dominant not in palette:
            palette.insert(0, dominant)

        strategy = obj.get("color_strategy", {})
        if isinstance(strategy, dict):
            for key in ["base", "shadow", "highlight", "texture"]:
                c = strategy.get(key)
                if self._is_hex_color(c) and c not in palette:
                    palette.append(c)

        if not palette:
            palette = ["#808080"]

        return palette[:8]

    def _normalize_object(self, obj: Dict[str, Any], index: int) -> Dict[str, Any]:
        bbox = self._normalize_bbox(obj.get("bbox", obj.get("approx_bbox")))
        palette = self._normalize_palette(obj)
        dominant = obj.get("dominant_color") or obj.get("color_hint")
        if not self._is_hex_color(dominant):
            dominant = palette[0]

        strategy = obj.get("color_strategy", {})
        if not isinstance(strategy, dict):
            strategy = {}

        strategy = {
            "base": strategy.get("base") if self._is_hex_color(strategy.get("base")) else dominant,
            "shadow": strategy.get("shadow") if self._is_hex_color(strategy.get("shadow")) else dominant,
            "highlight": strategy.get("highlight") if self._is_hex_color(strategy.get("highlight")) else dominant,
            "texture": strategy.get("texture") if self._is_hex_color(strategy.get("texture")) else dominant,
        }

        primitives = obj.get("suggested_primitives")
        if not isinstance(primitives, list) or not primitives:
            primitives = [{"type": "path", "priority": 1.0}]

        return {
            "id": obj.get("id", f"object_{index}"),
            "name": obj.get("name", f"object_{index}"),
            "semantic_type": obj.get("semantic_type", "other"),
            "detail_stage": int(max(1, min(5, obj.get("detail_stage", obj.get("suggested_layer", 3))))),
            "bbox": bbox,
            "approx_bbox": bbox,
            "area_ratio": self._clamp01(obj.get("area_ratio", (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])), 0.1),
            "importance": self._clamp01(obj.get("importance", 0.5), 0.5),
            "visual_complexity": self._clamp01(obj.get("visual_complexity", obj.get("complexity", 0.5)), 0.5),
            "description": obj.get("description", ""),
            "dominant_color": dominant,
            "color_palette": palette,
            "color_strategy": strategy,
            "suggested_primitives": primitives,
            "patch_plan": obj.get("patch_plan", None),
            "optimization_hint": obj.get("optimization_hint", {}),
        }

    def _regions_to_objects(self, result: Dict[str, Any]) -> List[Dict[str, Any]]:
        source = result.get("regions") or result.get("main_subjects") or []
        objects = []
        for i, item in enumerate(source):
            if not isinstance(item, dict):
                continue
            objects.append({
                "id": item.get("id", f"region_{i}"),
                "name": item.get("name", f"region_{i}"),
                "semantic_type": item.get("semantic_type", item.get("semantic_role", "other")),
                "bbox": item.get("bbox", [0.0, 0.0, 1.0, 1.0]),
                "area_ratio": item.get("area_ratio", 0.1),
                "importance": item.get("importance", 0.5),
                "visual_complexity": item.get("visual_complexity", item.get("complexity", 0.5)),
                "description": item.get("description", ""),
                "dominant_color": item.get("dominant_color", item.get("color_hint", "#808080")),
                "color_palette": item.get("color_palette", [item.get("color_hint", "#808080")]),
                "color_strategy": item.get("color_strategy", {}),
                "detail_stage": item.get("detail_stage", item.get("stage", 3)),
                "suggested_primitives": item.get("suggested_primitives", [{"type": "path", "priority": 1.0}]),
            })
        return objects

    def _normalize_result(self, result: Dict[str, Any]) -> Dict[str, Any]:
        default = self._default_result()
        for key, value in default.items():
            if key not in result:
                result[key] = value

        if not isinstance(result.get("global_style"), dict):
            result["global_style"] = default["global_style"]

        for key in ["canvas_color", "background_color"]:
            if not self._is_hex_color(result["global_style"].get(key)):
                result["global_style"][key] = default["global_style"][key]

        raw_objects = result.get("objects")
        if not isinstance(raw_objects, list) or not raw_objects:
            raw_objects = self._regions_to_objects(result)

        result["objects"] = [
            self._normalize_object(obj, i)
            for i, obj in enumerate(raw_objects)
            if isinstance(obj, dict)
        ]

        if not isinstance(result.get("stages"), list):
            result["stages"] = []

        if not result.get("scene_summary"):
            result["scene_summary"] = result.get("description", "")

        return result

    def analyze(self, image_path: str) -> Dict[str, Any]:
        prompt = self._build_prompt()
        text = self._call_llm(image_path, prompt)
        result = self._safe_json_loads(text)
        return self._normalize_result(result)
