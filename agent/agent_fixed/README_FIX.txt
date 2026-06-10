修复说明：
1. vision_analyzer.py：修复 self.llm_client 不存在的问题，改为直接使用 self.client 调用 Qwen VL；增加强 JSON 清洗；输出 objects，兼容后续 PaintingPlanner / RegionTreeBuilder。
2. painting_planner.py：兼容 objects / regions / main_subjects；统一 bbox 为 [x1,y1,x2,y2]。
3. region_tree_builder.py：兼容 objects / regions / main_subjects；统一 bbox；清洗 id。
4. stage_ai_planner.py：修复 JSON 解析不稳；补 bbox / parent_id / id 规范化；API key 改为环境变量。
5. region_tree_updater.py：补 bbox 规范化，避免 AI 输出非法 bbox 导致后续生成异常。
6. 文件名已恢复为正常导入名：primitive_proposer.py、svg_updater.py、mask_loss.py、constraint_loss.py。

运行前设置环境变量：
Windows PowerShell:
$env:DASHSCOPE_API_KEY="你的key"
python main_pipeline.py

cmd:
set DASHSCOPE_API_KEY=你的key
python main_pipeline.py
