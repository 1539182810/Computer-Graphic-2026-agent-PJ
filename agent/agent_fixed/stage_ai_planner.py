# stage_ai_planner.py

import base64
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List

from openai import OpenAI


class StageAIPlanner:
    def __init__(self, model: str = "qwen-vl-plus", api_key: str | None = None):
        api_key = api_key or os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Missing API key. Please set DASHSCOPE_API_KEY, or pass api_key to StageAIPlanner()."
            )
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        self.model = model

    def image_to_base64(self, image_path: str) -> str:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def guess_mime_type(self, image_path: str) -> str:
        suffix = Path(image_path).suffix.lower()
        if suffix in [".jpg", ".jpeg"]:
            return "image/jpeg"
        if suffix == ".webp":
            return "image/webp"
        return "image/png"

    def extract_json_text(self, text: str) -> str:
        if not isinstance(text, str):
            raise TypeError(f"AI output must be str, got {type(text)}")
        raw = text.strip()
        raw = re.sub(r"^```json\s*", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"^```\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1 and end > start:
            raw = raw[start:end + 1]
        raw = re.sub(r"//.*", "", raw)
        raw = re.sub(r"/\*.*?\*/", "", raw, flags=re.S)
        raw = re.sub(r",\s*([}\]])", r"\1", raw)
        return raw.strip()

    def safe_json_loads(self, text: str) -> Dict[str, Any]:
        cleaned = self.extract_json_text(text)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            print("\n========== RAW AI OUTPUT ==========")
            print(text)
            print("========== CLEANED JSON TEXT ==========")
            print(cleaned)
            print("========== JSON ERROR ==========")
            print(e)
            print("==================================\n")
            raise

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

    def load_tree_summary(self, region_tree_path: str) -> Dict[str, Any]:
        with open(region_tree_path, "r", encoding="utf-8") as f:
            tree = json.load(f)

        nodes = []

        def walk(node):
            if node.get("id") != "root":
                nodes.append({
                    "id": node.get("id"),
                    "name": node.get("name"),
                    "semantic_type": node.get("semantic_type"),
                    "bbox": node.get("bbox"),
                    "layer": node.get("layer"),
                    "patch_count": node.get("patch_count"),
                    "visual_complexity": node.get("visual_complexity"),
                })
            for child in node.get("children", []):
                walk(child)

        walk(tree["root"])
        return {"scene_summary": tree.get("scene_summary", ""), "existing_nodes": nodes[:120]}

    def normalize_plan(self, plan: Dict[str, Any], stage: int, tree_summary: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(plan, dict):
            plan = {}
        existing_ids = {"root"}
        for item in tree_summary.get("existing_nodes", []):
            if item.get("id"):
                existing_ids.add(item["id"])

        new_nodes = []
        raw_nodes = plan.get("new_nodes", [])
        if not isinstance(raw_nodes, list):
            raw_nodes = []

        for i, node in enumerate(raw_nodes):
            if not isinstance(node, dict):
                continue
            parent_id = node.get("parent_id") or "root"
            if parent_id not in existing_ids:
                parent_id = "root"
            node_id = node.get("id") or f"stage{stage}_node_{i}"
            node_id = re.sub(r"[^a-zA-Z0-9_\-]", "_", str(node_id))
            node["id"] = node_id
            node["parent_id"] = parent_id
            node["bbox"] = self.normalize_bbox(node.get("bbox"))
            node["detail_stage"] = max(1, min(int(node.get("detail_stage", stage)), 5))
            node.setdefault("semantic_type", "other")
            node.setdefault("importance", 0.5)
            node.setdefault("visual_complexity", 0.5)
            node.setdefault("suggested_primitives", [{"type": "path", "priority": 1.0}])
            node.setdefault("description", "")
            new_nodes.append(node)

        return {
            "stage": stage,
            "analysis": plan.get("analysis", ""),
            "new_nodes": new_nodes,
        }

    def plan_stage(self, input_image: str, rendered_image: str, region_tree_path: str, stage: int, output_path: str) -> Dict[str, Any]:
        input_b64 = self.image_to_base64(input_image)
        rendered_b64 = self.image_to_base64(rendered_image)
        input_mime = self.guess_mime_type(input_image)
        rendered_mime = self.guess_mime_type(rendered_image)
        tree_summary = self.load_tree_summary(region_tree_path)

        prompt = f"""
你是一个渐进式绘画 Agent 的 Stage Planner。
现在是 stage {stage}。

你会看到两张图片：原图、当前 SVG 渲染图。
你还会看到当前 region_tree 的已有节点摘要。

任务：比较原图和当前渲染图，判断当前阶段应该在哪些已有节点下面添加新的子节点。
这些新节点必须是有语义的绘画区域，而不是无意义随机色块。

核心原则：
1. 不要通过给单个节点大量 patch 来增加细节，应通过新增更细子节点增加细节。
2. 每个 new_node 的 patch 总数一般不要超过 80。
3. 如果某个区域需要超过 80 个 path，请拆成多个 new_nodes。
4. 不要输出 dog_head_fur patch=300 这种粗糙节点。
5. 应输出 dog_left_head_shadow、dog_right_head_highlight、dog_forehead_curl 这种细节点。
6. 所有图元最终都会生成为 <path fill="...">，suggested_primitives 里只写 path。
7. bbox 必须是 [x1,y1,x2,y2]，范围 0 到 1。
8. 新节点必须挂到已有 parent_id 下。

stage 规则：
stage 2: 主体结构补充，例如头、身体、耳朵、腿、建筑主体。
stage 3: 中等结构，例如毛发块、腿部块面、草地区域、阴影块。
stage 4: 小细节，例如眼睛、鼻子、嘴巴、舌头、边缘细节。
stage 5: 纹理、高光、阴影、毛发、草叶、笔触。

数量要求：
- stage 2: 5 到 16 个 new_nodes
- stage 3: 8 到 28 个 new_nodes
- stage 4: 10 到 35 个 new_nodes
- stage 5: 12 到 45 个 new_nodes

patch 数量建议：
- 大背景节点：20~60
- 主体大结构节点：20~70
- 中等结构节点：10~50
- 小细节节点：3~20
- 毛发/草叶/纹理节点：15~80

当前 region_tree 摘要：
{json.dumps(tree_summary, ensure_ascii=False)}

只输出合法 JSON，不要 Markdown，不要解释文字。
输出格式：
{{
  "stage": {stage},
  "analysis": "简短说明当前渲染图相比原图缺少什么",
  "new_nodes": [
    {{
      "parent_id": "已有节点 id",
      "id": "新节点 id",
      "name": "新节点名称",
      "semantic_type": "animal / ground / background / detail / shadow / highlight / texture / other",
      "bbox": [0.0, 0.0, 1.0, 1.0],
      "importance": 0.8,
      "visual_complexity": 0.7,
      "detail_stage": {stage},
      "suggested_primitives": [{{"type": "path", "priority": 1.0}}],
      "patch_plan": {{
        "base_patches": 10,
        "detail_patches": 10,
        "texture_patches": 10,
        "reason": "为什么需要这些图元"
      }},
      "description": "该区域要补充的绘画内容"
    }}
  ]
}}
"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:{input_mime};base64,{input_b64}"}},
                        {"type": "image_url", "image_url": {"url": f"data:{rendered_mime};base64,{rendered_b64}"}},
                    ],
                }
            ],
        )

        text = response.choices[0].message.content
        plan = self.safe_json_loads(text)
        plan = self.normalize_plan(plan, stage, tree_summary)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(plan, f, ensure_ascii=False, indent=2)
        return plan
