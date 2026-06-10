# main_pipeline.py

import json
import os
import cv2

from vision_analyzer import VisionAnalyzer
from painting_planner import PaintingPlanner
from svg_generator import SVGGenerator
from svg_metadata_manager import SVGMetadataManager
from diffvg_stage_optimizer import DiffVGStageOptimizer
from primitive_proposer import PrimitiveProposer
from svg_updater import SVGUpdater
from region_tree_builder import RegionTreeBuilder
from region_tree_svg_generator import RegionTreeSVGGenerator
from stage_ai_planner import StageAIPlanner
from region_tree_updater import RegionTreeUpdater


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def render_svg_to_png(svg_path, png_path):
    import cairosvg

    cairosvg.svg2png(
        url=svg_path,
        write_to=png_path
    )


def main():
    input_image = "input.png"

    img = cv2.imread(input_image)

    if img is None:
        raise FileNotFoundError(f"Image not found: {input_image}")

    height, width = img.shape[:2]

    print(f"Input image size: {width} x {height}")

    # ==============================
    # 1. Vision
    # ==============================

    if os.path.exists("vision_result.json"):
        print("Using existing vision_result.json")
        vision_result = load_json("vision_result.json")
    else:
        print("Generating vision_result.json with multimodal model...")
        analyzer = VisionAnalyzer()
        vision_result = analyzer.analyze(input_image)
        save_json(vision_result, "vision_result.json")

    # ==============================
    # 2. Planner
    # ==============================

    planner = PaintingPlanner()

    painting_plan = planner.build_plan(vision_result)

    stage_planner = StageAIPlanner()
    
    tree_updater = RegionTreeUpdater()

    save_json(
        painting_plan,
        "painting_plan.json"
    )

    # ==============================
    # 3. Initial SVG
    # ==============================

    tree_builder = RegionTreeBuilder()

    region_tree = tree_builder.build_tree(
        vision_result
    )

    tree_builder.save_tree(
        region_tree,
        "region_tree.json"
    )

    tree_generator = RegionTreeSVGGenerator(
        width=width,
        height=height
    )

    svg_code = tree_generator.generate(
        region_tree
    )

    tree_generator.save_svg(
        svg_code,
        "stage0_initial.svg"
    )

    # ==============================
    # 4. Metadata
    # ==============================

    metadata_manager = SVGMetadataManager()

    metadata = metadata_manager.extract_metadata(
        "stage0_initial.svg"
    )

    metadata_manager.save_metadata(
        metadata,
        "svg_metadata.json"
    )

    if hasattr(metadata_manager, "metadata_statistics"):
        stats = metadata_manager.metadata_statistics(metadata)
        metadata_manager.save_statistics(
            stats,
            "svg_metadata_stats.json"
        )

    # ==============================
    # 5. Components
    # ==============================

    optimizer = DiffVGStageOptimizer()

    proposer = PrimitiveProposer(
        width=width,
        height=height
    )

    updater = SVGUpdater(
        width=width,
        height=height
    )

    current_svg = "stage0_initial.svg"

    stage_iters = {
        1: 30,
        2: 30,
        3: 60,
        4: 60,
        5: 60
    }

    refine_iters = {
        3: 30,
        4: 30,
        5: 30
    }

    proposal_threshold = {
        3: 0.10,
        4: 0.07,
        5: 0.05
    }

    proposal_max_regions = {
        3: 60,
        4: 100,
        5: 140
    }

    # ==============================
    # 6. Progressive Stages
    # ==============================

    for stage in range(1, 6):
        print(f"\n===== Stage {stage} =====")

        optimized_svg = f"stage{stage}_optimized.svg"

        optimizer.optimize_stage(
            svg_path=current_svg,
            target_path=input_image,
            painting_plan_path="painting_plan.json",
            metadata_path="svg_metadata.json",
            current_stage=stage,
            num_iter=stage_iters.get(stage, 200),
            output_svg=optimized_svg
        )

        rendered_png = f"stage{stage}_render.png"

        render_svg_to_png(
            optimized_svg,
            rendered_png
        )

        # Stage 3 之后开始根据误差新增图元
        if stage >= 2:
            ai_plan_path = f"stage{stage}_ai_plan.json"

            ai_plan = stage_planner.plan_stage(
                input_image=input_image,
                rendered_image=rendered_png,
                region_tree_path="region_tree.json",
                stage=stage,
                output_path=ai_plan_path
            )

            with open("region_tree.json", "r", encoding="utf-8") as f:
                region_tree = json.load(f)

            region_tree = tree_updater.apply_plan(
                region_tree,
                ai_plan
            )

            tree_updater.save_tree(
                region_tree,
                "region_tree.json"
            )

            svg_code = tree_generator.generate(
                region_tree
            )

            updated_svg = f"stage{stage}_with_ai_nodes.svg"

            tree_generator.save_svg(
                svg_code,
                updated_svg
            )

            metadata = metadata_manager.extract_metadata(
                updated_svg
            )

            metadata_manager.save_metadata(
                metadata,
                "svg_metadata.json"
            )

            refined_svg = f"stage{stage}_refined.svg"

            optimizer.optimize_stage(
                svg_path=updated_svg,
                target_path=input_image,
                painting_plan_path="painting_plan.json",
                metadata_path="svg_metadata.json",
                current_stage=stage,
                num_iter=refine_iters.get(stage, 150),
                output_svg=refined_svg
            )

            current_svg = refined_svg

            refined_png = f"stage{stage}_refined_render.png"

            render_svg_to_png(
                refined_svg,
                refined_png
            )
        else:
            current_svg = optimized_svg
        
    # ==============================
    # 7. Final DiffVG refine
    # ==============================

    final_refined_svg = "final_refined_200.svg"

    print("\n===== Final DiffVG Refine 200 =====")

    optimizer.optimize_stage(
        svg_path="stage5_refined_render.svg",
        target_path=input_image,
        painting_plan_path="painting_plan.json",
        metadata_path="svg_metadata.json",
        current_stage=5,
        num_iter=200,
        output_svg=final_refined_svg
    )

    current_svg = final_refined_svg

    render_svg_to_png(
        current_svg,
        "final_refined_200_render.png"
    )

    print("\n====================")
    print("Pipeline Finished")
    print("====================")
    print(f"Final SVG: {current_svg}")


if __name__ == "__main__":
    main()