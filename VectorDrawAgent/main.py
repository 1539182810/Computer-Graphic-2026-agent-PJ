from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = PROJECT_DIR.parent
LOCAL_DIFFVG = WORKSPACE_DIR / "diffvg"
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
if LOCAL_DIFFVG.exists() and str(LOCAL_DIFFVG) not in sys.path:
    sys.path.insert(0, str(LOCAL_DIFFVG))

from agents.rule_based_generator import RuleBasedVectorAgent
from core.diffvg_optimizer import DiffVGOptimizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rule-based VectorDrawAgent MVP.")
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--prompt", type=str, help="Text prompt, e.g. 'draw a simple cat'.")
    input_group.add_argument("--target_image", type=Path, help="Reference image optimized by diffvg.")
    parser.add_argument("--output_dir", type=Path, default=PROJECT_DIR / "outputs" / "run")
    parser.add_argument("--iterations", type=int, default=0, help="diffvg optimization iterations.")
    parser.add_argument("--lr", type=float, default=0.01, help="Optimizer learning rate.")
    parser.add_argument(
        "--optimize_geometry",
        action="store_true",
        help="Also optimize geometry. By default only colors are optimized for better structural stability.",
    )
    parser.add_argument("--canvas_width", type=int, default=256)
    parser.add_argument("--canvas_height", type=int, default=256)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.target_image is not None and not args.target_image.exists():
        raise FileNotFoundError(
            f"Target image does not exist: {args.target_image}\n"
            "Please pass a real image path, for example: "
            "--target_image \"D:\\path\\to\\your\\image.png\""
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    agent = RuleBasedVectorAgent(args.canvas_width, args.canvas_height)
    scene = agent.create_scene(prompt=args.prompt, target_image=args.target_image)
    optimizer = DiffVGOptimizer(scene.canvas_width, scene.canvas_height)

    init_image = optimizer.render(scene, seed=0)
    optimizer.save_png(init_image, args.output_dir / "initial.png")
    optimizer.save_svg(scene, args.output_dir / "initial.svg")

    result = None
    if args.target_image is not None:
        target = optimizer.load_target_image(args.target_image)
        result = optimizer.optimize(
            scene,
            target,
            iterations=args.iterations,
            lr=args.lr,
            optimize_geometry=args.optimize_geometry,
        )
    elif args.iterations > 0:
        print("No --target_image was provided; optimization is skipped for prompt-only generation.")

    final_image = optimizer.render(scene, seed=999)
    optimizer.save_png(final_image, args.output_dir / "render.png")
    optimizer.save_svg(scene, args.output_dir / "final.svg")
    optimizer.save_steps(scene, args.output_dir / "drawing_steps.json")
    optimizer.save_drawing_process(scene, args.output_dir / "process")

    print(f"SVG: {args.output_dir / 'final.svg'}")
    print(f"Render: {args.output_dir / 'render.png'}")
    print(f"Steps: {args.output_dir / 'drawing_steps.json'}")
    print(f"Process: {args.output_dir / 'process'}")
    if result is not None:
        print(
            "Optimization: "
            f"best_loss={result.best_loss}, accepted={result.accepted_steps}, "
            f"rejected={result.rejected_steps}"
        )


if __name__ == "__main__":
    main()
