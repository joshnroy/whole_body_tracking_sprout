# Teaser figure (safety critic, left jab)

Files needed to re-render the page-1 teaser figure of the ECE 532 final report
at any resolution. Large files here are stored with Git LFS (see the
`teaser/**` rules in the repo's `.gitattributes`); run `git lfs install` once
before cloning or pulling.

| Folder | What goes here |
|---|---|
| `scene/` | The Blender scene, `s23_scene.blend`, with all external data packed in |
| `data/` | Pose and rollout data: `s23_blender_states.pkl`, `rollout_cache.pkl`, `s23_vs_grids_and_traces.npz`, and the jab motion `sprout_jab_left_faunalab.npz` |
| `scripts/` | `render_s23_blender_rows.py`, `export_s23_states.py`, `compose_s23_dial_mpc.py`, with paths relative to the repo root |
| `frames/` | Rendered frames (PNG, already LFS-tracked repo-wide) |

The poses must be the ones from the original run (base policy crashes at
step 52, 2.52 m/s at t = 1.04 s); do not re-roll them.
