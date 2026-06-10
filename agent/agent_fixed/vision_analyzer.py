# vision_analyzer.py

import base64
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List

from openai import OpenAI


class VisionAnalyzer:
    def __init__(self, model: str = "qwen-vl-plus", api_key: str | None = None):
        api_key = api_key or os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Missing API key. Please set DASHSCOPE_API_KEY, or pass api_key to VisionAnalyzer()."
            )

        self.client = OpenAI(
            api_key=api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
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

    def _extract_json_text(self, text: str) -> str:
        if not isinstance(text, str):
            raise TypeError(f"LLM output must be str, got {type(text)}")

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
        return text.strip()

    def _safe_json_loads(self, text: str) -> Dict[str, Any]:
        raw_text = text
        text = self._extract_json_text(text)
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
            # 兼容 [x, y, width, height]
            x, y, w, h = [self._clamp01(v) for v in bbox]
            x1, y1, x2, y2 = x, y, self._clamp01(x + w), self._clamp01(y + h)
        if x2 <= x1 or y2 <= y1:
            return [0.2, 0.2, 0.8, 0.8]
        return [x1, y1, x2, y2]

    def _region_to_object(self, item: Dict[str, Any], index: int) -> Dict[str, Any]:
        semantic = item.get("semantic_type") or item.get("semantic_role") or item.get("type") or "other"
        complexity = item.get("visual_complexity", item.get("complexity", 0.5))
        detail_stage = item.get("detail_stage", item.get("suggested_layer", item.get("stage", 3)))
        return {
            "id": item.get("id", f"object_{index}"),
            "name": item.get("name", f"object_{index}"),
            "semantic_type": semantic,
            "importance": item.get("importance", 0.5),
            "visual_complexity": complexity,
            "bbox": self._normalize_bbox(item.get("bbox", item.get("approx_bbox"))),
            "approx_bbox": self._normalize_bbox(item.get("bbox", item.get("approx_bbox"))),
            "description": item.get("description", ""),
            "detail_stage": detail_stage,
            "suggested_layer": detail_stage,
            "suggested_primitives": item.get("suggested_primitives", [{"type": "path", "priority": 1.0}]),
            "patch_plan": item.get("patch_plan"),
            "optimization_hint": item.get("optimization_hint", {}),
        }

    def _default_result(self) -> Dict[str, Any]:
        return {
            "scene_type": "unknown",
            "scene_summary": "",
            "description": "",
            "canvas": {"width": 512, "height": 512},
            "objects": [],
            "global_style": {},
            "constraints": {},
        }

    def _build_prompt(self) -> str:
        return """
你是一个给 SVG 绘画 Agent 使用的视觉分析模块。
请分析输入图片，输出可以直接被 Python 程序读取的 JSON。

必须输出以下字段：
{
  "scene_type": "animal / portrait / landscape / object / other",
  "scene_summary": "一句话概括画面",
  "description": "更具体的画面描述",
  "canvas": {"width": 512, "height": 512},
  "global_style": {
    "color_style": "realistic / flat / cartoon / watercolor / unknown",
    "lighting": "soft / strong / unknown",
    "background": "simple / complex / unknown"
  },
  "constraints": {
    "avoid_noise": true,
    "prefer_semantic_regions": true
  },
  "objects": [
    {
      "id": "unique_id",
      "name": "语义区域名称",
      "semantic_type": "background / sky / ground / animal / human / building / tree / detail / shadow / highlight / texture / other",
      "bbox": [0.0, 0.0, 1.0, 1.0],
      "approx_bbox": [0.0, 0.0, 1.0, 1.0],
      "importance": 0.8,
      "visual_complexity": 0.7,
      "detail_stage": 2,
      "suggested_layer": 2,
      "suggested_primitives": [{"type": "path", "priority": 1.0}],
      "patch_plan": {
        "base_patches": 20,
        "detail_patches": 10,
        "texture_patches": 0,
        "reason": "为什么需要这些图元"
      },
      "description": "该区域应画什么"
    }
  ]
}

规则：
1. bbox 和 approx_bbox 必须是 [x1, y1, x2, y2]，不是 [x, y, w, h]。
2. 所有坐标都是 0 到 1 的相对坐标。
3. x2 必须大于 x1，y2 必须大于 y1。
4. 先输出大区域，再输出子区域。
5. 不要给无意义噪声分配大量图元。
6. 主体和复杂区域可以更激进，但单个区域总 patch 不要超过 80。
7. suggested_primitives 只使用 path，除非极简单背景才可用 rect。
8. detail_stage 范围为 1 到 5。
9. 输出 8 到 30 个 objects，复杂图像可以更多，但不要堆无意义图元。

IMPORTANT:
只输出合法 JSON。
不要输出 Markdown。
不要包裹 ```json。
所有 key 和字符串必须使用英文双引号。
不能使用单引号。
不能有尾随逗号。
不能写注释。
不能在 JSON 外输出解释。
"""

    def _call_llm(self, image_path: str, prompt: str) -> str:
        image_b64 = self._image_to_base64(image_path)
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
                            "image_url": {"url": f"data:{mime};base64,{image_b64}"},
                        },
                    ],
                }
            ],
        )
        return response.choices[0].message.content

    def _normalize_result(self, result: Dict[str, Any]) -> Dict[str, Any]:
        default = self._default_result()
        if not isinstance(result, dict):
            result = {}

        for key, value in default.items():
            result.setdefault(key, value)

        result["scene_summary"] = result.get("scene_summary") or result.get("description", "")

        raw_objects = result.get("objects")
        if not isinstance(raw_objects, list) or len(raw_objects) == 0:
            raw_objects = []
            for item in result.get("regions", []) if isinstance(result.get("regions"), list) else []:
                raw_objects.append(item)
            for item in result.get("main_subjects", []) if isinstance(result.get("main_subjects"), list) else []:
                raw_objects.append(item)

        objects = [self._region_to_object(obj, i) for i, obj in enumerate(raw_objects) if isinstance(obj, dict)]
        result["objects"] = objects
        return result

    def analyze(self, image_path: str) -> Dict[str, Any]:
        text = self._call_llm(image_path, self._build_prompt())
        result = self._safe_json_loads(text)
        return self._normalize_result(result)
