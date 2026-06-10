# VectorDrawAgent

VectorDrawAgent is a small MVP built on top of diffvg. It accepts either a text
prompt or a reference image, creates an initial vector scene with a rule-based
generator, optionally optimizes differentiable SVG parameters against a target
image, and writes:

- final SVG with `drawing_step` attributes on every drawable element
- rendered PNG
- human-readable drawing steps as JSON

## Quick start

Run the cat demo:

```powershell
python VectorDrawAgent/main.py --prompt "draw a simple cat" --output_dir VectorDrawAgent/outputs/cat
```

Optimize against a target image:

```powershell
python VectorDrawAgent/main.py --target_image path/to/reference.png --output_dir VectorDrawAgent/outputs/from_image
```

By default, reference-image optimization only adjusts colors. This keeps the
initial vector structure readable. If you want diffvg to also move geometry,
add `--optimize_geometry`:

```powershell
python VectorDrawAgent/main.py --target_image path/to/reference.png --iterations 300 --optimize_geometry --output_dir VectorDrawAgent/outputs/from_image
```

Each run writes:

- `initial.svg` / `initial.png`
- `final.svg` with `drawing_step`, `drawing_order`, and `drawing_role`
- `render.png`
- `drawing_steps.json`
- `process/step_XX.svg` and `process/step_XX.png`

The project expects the local `diffvg` checkout to live next to this directory:

```text
diffvg_source - 副本/
  diffvg/
  VectorDrawAgent/
```

If diffvg has not been built/installed yet, install it following the upstream
diffvg build instructions first.
