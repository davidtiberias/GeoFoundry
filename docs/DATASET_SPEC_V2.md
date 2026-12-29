# GeoFoundry Synthetic Geometry Dataset Specification v2

- **Status:** Draft (Formal Spec — Ready for Implementation after Stage 01B.1)
- **Schema Version:** `2.0`
- **Reconciled With:** Existing v1 generator ([geometry_factory.py](../src/data/geometry_factory.py), [annotation_writer.py](../src/data/annotation_writer.py), [validator.py](../src/data/validator.py)) and active Stage 01 / 01B.1 configs ([stage_01.yaml](../configs/stage_01.yaml), [stage_01b_1.yaml](../configs/stage_01b_1.yaml)).

> **Core Invariant:** Every ground-truth label is computed mathematically in **GeoCore** *before* rasterization. Labels are never derived from rendered pixels, and visual appearance variation is always controlled independently from geometric complexity.

---

## 1. Objectives & Design Principles

1. **One Configurable Generator, Eight Core Configurations (`D01`–`D08`):** Produce all eight initial geometric configurations from a single versioned generator rather than eight separate scripts or dataset engines.
2. **One Model Family, Shared Encoder + Specialized Heads:** Support `point_head` (keypoint heatmaps) and `line_head` (line masks/endpoints/orientation fields) from the same annotation source without regenerating data when new heads are introduced.
3. **Orthogonal Complexity Axes:** Never combine a new geometric capability (e.g., lines, intersections) with new visual degradations (e.g., blur, noise, textured backgrounds) in the same experimental step.
4. **Replay-Ready & Anti-Forgetting:** Every configuration has disjoint `training`, `validation`, and `testing` seed families. The `testing` split is permanently frozen as the regression suite for all subsequent milestones.
5. **Backward Compatibility with v1:** Existing v1 annotations (`sample_id`, `stage`, `image`, `image_width`, `image_height`, `image_channels`, `geometry.points`, `geometry.edges`, `geometry.curves`, `rendering`, `seed`) remain readable by **GeoGenerator** and **GeoEvaluator**. A v2 reader detects `schema_version == "2.0"` and falls back to v1 defaults when absent.

---

## 2. Universal Annotation Schema v2

Each sample consists of an immutable PNG image and a matching JSON annotation stored at:

```plaintext
datasets/generated/<collection_version>/<config_id>/<split>/
├── images/<sample_id>.png
├── annotations/<sample_id>.json
└── manifest.json
```

### 2.1 Sample JSON Format (`schema_version: "2.0"`)

```json
{
  "schema_version": "2.0",
  "sample_id": "d05_trn_000001",
  "collection": "geofoundry_v2_001",
  "config_id": "D05",
  "split": "training",
  "milestone": "M03",
  "seed": 1500001,

  "image": {
    "path": "images/d05_trn_000001.png",
    "width": 128,
    "height": 128,
    "channels": 3,
    "color_space": "RGB"
  },

  "geometry": {
    "type": "mixed_primitives",
    "points": [
      {
        "id": "p000",
        "x": 32.5,
        "y": 48.25,
        "kind": "explicit",
        "role": "endpoint",
        "radius": 2.5,
        "color": [0, 0, 0],
        "opacity": 1.0,
        "z_order": 2
      }
    ],
    "lines": [
      {
        "id": "l000",
        "x1": 32.5,
        "y1": 48.25,
        "x2": 96.0,
        "y2": 80.75,
        "length": 71.3377,
        "angle_deg": 27.098,
        "thickness": 2.0,
        "cap_style": "round",
        "color": [0, 0, 0],
        "opacity": 1.0,
        "z_order": 1
      }
    ],
    "curves": [],
    "relationships": [
      {
        "id": "r000",
        "type": "endpoint_contact",
        "source_id": "p000",
        "target_id": "l000",
        "contact_point": [32.5, 48.25],
        "distance_px": 0.0,
        "meta": {
          "endpoint": "start"
        }
      }
    ]
  },

  "rendering": {
    "background_type": "solid",
    "background_color": [255, 255, 255],
    "antialiasing": true,
    "supersampling": 4
  },

  "degradation": {
    "enabled": false,
    "blur_sigma": 0.0,
    "noise_std": 0.0,
    "jpeg_quality": null,
    "fade_factor": 1.0
  },

  "targets": {
    "point_count": 1,
    "line_count": 1,
    "curve_count": 0,
    "active_heads": ["point", "line"]
  }
}
```

### 2.2 Field Definitions & Invariants

| Field | Semantics |
| --- | --- |
| `points[].id` | Unique per sample, zero-padded string (`p000`, `p001`, ...). Never reused across primitives. |
| `points[].x`, `y` | Subpixel coordinates in **image pixel space** (`0 <= x <= width`, `0 <= y <= height`). Origin is top-left `(0, 0)`. |
| `points[].kind` | `"explicit"` (drawn as a visible dot) or `"implicit"` (mathematical corner/endpoint/intersection with no dot marker; reserved for M04+). |
| `points[].role` | `"standalone"`, `"endpoint"`, `"intersection"`, `"interior_overlap"`, or `"near_miss"`. |
| `lines[].id` | Unique per sample (`l000`, `l001`, ...). |
| `lines[].x1,y1,x2,y2` | Exact segment endpoints in image pixel space. Normalized direction and angle are derived from `(x2 - x1, y2 - y1)`. |
| `lines[].length` | `hypot(x2 - x1, y2 - y1)` in pixels (float, rounded to 4 decimals). |
| `lines[].angle_deg` | `degrees(atan2(y2 - y1, x2 - x1))` normalized to `[0, 180)` for undirected line segments. |
| `geometry.curves[]` | Reserved for M07 (quadratic/cubic Bézier curves with `p0..p3` control points). Empty list in `D01`–`D08`. |
| `geometry.relationships[]` | Typed geometric predicates between existing primitive IDs (`R0`–`R4`, Section 4). |
| `z_order` | Ascending draw order during rasterization. Lower values are drawn first; higher values paint on top. |
| `targets.active_heads` | Declares which prediction heads are supervised on this sample (`["point"]`, `["line"]`, or `["point", "line"]`). |

> **Rule:** Coordinates in `geometry` store **mathematical truth**. For lines, `cap_style: "round"` does not extend `(x1, y1)` or `(x2, y2)`.

### 2.3 Split Manifest (`manifest.json`)

```json
{
  "schema_version": "2.0",
  "collection": "geofoundry_v2_001",
  "config_id": "D05",
  "split": "training",
  "seed_base": 1500000,
  "seed_end": 1502799,
  "count": 2800,
  "samples": [
    {
      "sample_id": "d05_trn_000000",
      "image": "images/d05_trn_000000.png",
      "annotation": "annotations/d05_trn_000000.json",
      "point_count": 1,
      "line_count": 1,
      "relationship_types": ["independent"]
    }
  ]
}
```

### 2.4 Mapping from v1 to v2

| v1 Field | v2 Field | Migration Note |
| --- | --- | --- |
| *(absent)* | `schema_version` | Missing implies `"1.0"`. |
| `image`, `image_width`, `image_height`, `image_channels` | `image.{path,width,height,channels}` | Reader accepts either flat v1 keys or nested v2 `image` object. |
| `geometry.points[].id` (int) | `geometry.points[].id` (str `"p000"`) | Reader coerces int IDs cleanly for backwards compatibility. |
| `geometry.edges` | `geometry.lines` / `relationships` | `lines` holds rasterized segments; `edges` remains for graph-level topology in M05+. |
| `rendering.point_radii`, `foreground_values` | Per-primitive `radius`, `color`, `opacity` | Eliminates parallel-array drift. |

---

## 3. The Eight Initial Configurations (`D01`–`D08`)

All counts below are **initial experimental targets** split **70% / 15% / 15%** (`training` / `validation` / `testing`). Total: **34,000 samples** across the v2 baseline collection.

| ID | Configuration | Milestone | Points | Lines | Total | Train / Val / Test | Seed Base (T / V / E) | Active Heads | Default Relationship Mode |
| --- | --- | --- | :---: | :---: | :---: | :---: | :---: | --- | --- |
| **D01** | Single dot | M01 | `1` | `0` | 3,000 | 2,100 / 450 / 450 | `1100k / 1120k / 1140k` | `point` | `independent` |
| **D02** | Multiple dots | M01 | `1–20`* | `0` | 4,000 | 2,800 / 600 / 600 | `1200k / 1220k / 1240k` | `point` | `independent` |
| **D03** | Single line | M02 | `0` | `1` | 3,000 | 2,100 / 450 / 450 | `1300k / 1320k / 1340k` | `line` | `independent` |
| **D04** | Multiple lines | M02 | `0` | `2–10` | 4,000 | 2,800 / 600 / 600 | `1400k / 1420k / 1440k` | `line` | `independent` |
| **D05** | Single dot + single line | M03 | `1` | `1` | 4,000 | 2,800 / 600 / 600 | `1500k / 1520k / 1540k` | `point, line` | `independent` (then `R1–R4`) |
| **D06** | Multiple dots + single line | M03 | `2–10` | `1` | 5,000 | 3,500 / 750 / 750 | `1600k / 1620k / 1640k` | `point, line` | `independent` (then `R1–R4`) |
| **D07** | Single dot + multiple lines | M03 | `1` | `2–8` | 5,000 | 3,500 / 750 / 750 | `1700k / 1720k / 1740k` | `point, line` | `independent` (then `R1–R4`) |
| **D08** | Multiple dots + multiple lines | M03 | `2–12` | `2–8` | 6,000 | 4,200 / 900 / 900 | `1800k / 1820k / 1840k` | `point, line` | `independent` (then `R1–R4`) |

*\*For sublevel progression inside **D02**, keep `count` stratified (`1–10` first, then `11–20`) matching the Stage 01B curriculum.*

### 3.1 Important Note on Implicit vs. Explicit Points in `D03`–`D08`

- In **M02 (`D03`, `D04`)**, line endpoints are **not** marked as explicit dots. The `point` head is **not** penalized for ignoring bare line endpoints unless a future experiment explicitly enables `implicit` endpoint supervision.
- In **M03 (`D05`–`D08`)**, `point` targets correspond strictly to `kind == "explicit"` dots; `line` targets correspond strictly to `geometry.lines[]`.
- In **M04 (Relationships & Intersections)**, `implicit` points (endpoints, T-junctions, crossings) may be added as a separate annotated class without breaking M01–M03 evaluation.

---

## 4. Relationship Taxonomy (`R0`–`R4`)

Relationships are computed strictly from exact mathematical coordinates using the Euclidean point-to-segment distance $d(P, \overline{AB})$ and segment-segment intersection test.

| Code | Type | Applies To | Mathematical Definition (with tolerance $\varepsilon = 0.5\text{ px}$, gap band $\delta \in [2.0, 6.0]\text{ px}$) | Role Assigned |
| --- | --- | --- | --- | --- |
| **R0** | `independent` | Any pair | Distance between primitives $> \delta + r_p + t_l/2$ (no contact, no overlap, not near). | `standalone` |
| **R1** | `endpoint_contact` | Point–Line | $\min(\|P - A\|, \|P - B\|) \le \varepsilon$. `meta.endpoint` is `"start"` or `"end"`. | `endpoint` |
| **R2** | `intersection` | Line–Line (or Point at crossing) | Two non-collinear segments intersect at interior point $I$ (distance from endpoints $> \varepsilon$). Records `contact_point = [Ix, Iy]`. | `intersection` |
| **R3** | `near_contact` | Point–Line, Line–Line, Point–Point | Not touching, but surface-to-surface gap is within $(0, \delta]$. Teaches that proximity $\ne$ connectivity. | `near_miss` |
| **R4** | `overlap` | Point–Line (interior), Point–Point, Collinear Lines | Point lies on segment interior ($d(P, \overline{AB}) \le \varepsilon$ and distance to both endpoints $> \varepsilon$), or disks/segments share area. Records `z_order` dominance. | `interior_overlap` |

> **Ambiguity Prevention:** During M01–M03 baseline generation (`D01`–`D08`), enforce `independent` placement first. Introduce `R1`–`R4` as controlled mixed-relationship variants in M04 so the model first masters *what* primitives exist before learning *how* they relate.

---

## 5. Controlled Variation Dimensions

Each dimension is an explicit YAML block. **Rule:** Change **at most one** dimension group per experiment.

### 5.1 Geometric Dimensions

| Dimension | Enum / Range Values |
| --- | --- |
| `primitive_count` | Buckets: `1`, `2`, `3`, `4–5`, `6–10`, `11–20` |
| `dot_radius_px` | Tiny `1.0–2.0`, Small `2.0–3.5`, Medium `3.5–5.0`, Large `5.0–6.0` |
| `line_length_px` | Short `10–30`, Medium `30–70`, Long `70–115` |
| `line_thickness_px` | Thin `1.0–1.5`, Medium `1.5–3.0`, Thick `3.0–5.0` |
| `line_orientation` | `horizontal`, `vertical`, `diagonal` ($\pm 45^\circ \pm 2^\circ$), `arbitrary` ($[0^\circ, 180^\circ)$) |
| `position_zone` | `centered` (middle 40%), `edges`, `corners`, `random` (with `margin`) |
| `spacing_mode` | `far` ($\ge 16\text{ px}$), `normal` ($\ge 10\text{ px}$), `close` ($3\text{–}9\text{ px}$), `touching` ($\approx 0$), `overlapping` ($< 0$) |

### 5.2 Visual Appearance Dimensions (Orthogonal to Geometry)

| Dimension | Values |
| --- | --- |
| `color_mode` | `black` (`[0,0,0]`), `grayscale` (luminance range), `palette` (named RGB list), `rgb` (controlled RGB range with minimum contrast vs. background) |
| `opacity` | `1.0` initially; `[0.4, 1.0]` in appearance-variation runs |
| `background_type` | `solid` white `[255,255,255]` initially; later `solid_gray`, `gradient`, `textured` |
| `contrast_min` | Minimum perceptual distance from background (e.g., $\Delta L \ge 40$ on 0–255 scale) to prevent invisible ground-truth dots/lines |

### 5.3 Rendering & Degradation Dimensions

| Dimension | Values |
| --- | --- |
| `resolution` | `[128, 128]` default; configurable `[256, 256]`+ for resolution-generalization tests |
| `antialiasing` / `supersampling` | `true` / `4` default |
| `blur_sigma` | `0.0` default; `0.3–1.5` when enabled |
| `noise_std` | `0.0` default; `2.0–20.0` when enabled |
| `jpeg_quality` | `null` default; `40–90` when enabled |
| `fade_factor` | `1.0` default; `0.4–0.9` for faint lines/dots |

---

## 6. Unified Generator Configuration Schema (YAML)

```yaml
schema_version: "2.0"

collection:
  name: geofoundry_v2_001
  root_dir: datasets/generated/geofoundry_v2_001
  config_id: D05
  milestone: M03

resolution:
  width: 128
  height: 128
  channels: 3

splits:
  training:
    count: 2800
    seed_base: 1500000
  validation:
    count: 600
    seed_base: 1520000
  testing:
    count: 600
    seed_base: 1540000

geometry:
  points:
    enabled: true
    count: { min: 1, max: 1 }
    kind: explicit
    position_zone: random
    margin: 8
    subpixel: true
    radius: { min: 1.0, max: 5.0 }
  lines:
    enabled: true
    count: { min: 1, max: 1 }
    length: { min: 15.0, max: 90.0 }
    thickness: { min: 1.0, max: 3.0 }
    orientation: arbitrary
    cap_style: round
    margin: 8
    subpixel: true
  curves:
    enabled: false
  relationships:
    allowed: [independent]       # Expand to [endpoint_contact, intersection, near_contact, overlap] in M04
    minimum_separation: 10.0
    near_gap_range: [2.0, 6.0]
    contact_tolerance: 0.5
    max_placement_attempts: 500

rendering:
  background:
    type: solid
    color: [255, 255, 255]
  antialiasing: true
  supersampling: 4
  points_appearance:
    color_mode: black
    values: [[0, 0, 0]]
    opacity: { min: 1.0, max: 1.0 }
    min_contrast: 40
  lines_appearance:
    color_mode: black
    values: [[0, 0, 0]]
    opacity: { min: 1.0, max: 1.0 }
    min_contrast: 40

degradation:
  enabled: false
  blur_sigma: 0.0
  noise_std: 0.0
  jpeg_quality: null
  fade_factor: 1.0
```

---

## 7. Split Isolation & Anti-Forgetting Replay Policy

1. **Disjoint Seed Ranges:** Each `(config_id, split)` reserves a non-overlapping block of `20,000` integer seeds (`seed_base` to `seed_base + 19999`). Seed overlap between splits is a hard validation error.
2. **Frozen Test Regression Suite:** Once `testing` is generated for a collection version (`geofoundry_v2_001`), it is **read-only**. Model promotion requires evaluating against *all* previously learned configs' frozen `testing` splits.
3. **Progressive Training with Replay:**

| Experiment | New Config | Replay Configs | Promotion Gate |
| --- | --- | --- | --- |
| E01 | `D01` | — | `D01` pass |
| E02 | `D02` | `D01` | `D01` retained + `D02` pass |
| E03 | `D03` | `D01, D02` | `D01–D02` retained + `D03` pass |
| E04 | `D04` | `D01–D03` | `D01–D03` retained + `D04` pass |
| E05–E08 | `D05`–`D08` | `D01`..prev | All previous retained + new pass |

> **Sampling Rule:** During replay training, sample a configurable ratio (e.g., 50% new config, 50% stratified across previous configs) rather than blindly concatenating unequal dataset sizes.

---

## 8. Automated Validation Rules

Every generated split must pass **all hard gates** before entering training.

### 8.1 Per-Sample Hard Gates

1. **Image Integrity:** File exists, opens cleanly in Pillow, matches `(width, height)`, mode matches `channels` (`"L"` for 1, `"RGB"` for 3), contains no NaN/empty corruption.
2. **Bounds Check:** Every point `(x, y)` and every line endpoint `(x1, y1)`, `(x2, y2)` lies within `[0, width] × [0, height]`.
3. **Count Check:** `len(points)` and `len(lines)` lie inside configured `[min, max]`, and match `targets.point_count` / `targets.line_count`.
4. **Unique IDs & Valid References:** All IDs across `points`, `lines`, `curves`, and `relationships` are unique. Every `relationship.source_id` and `target_id` references an existing primitive ID.
5. **Non-Degenerate Lines:** Every line satisfies `length >= configured_min_length` (never zero-length) and `abs(length - hypot(x2-x1, y2-y1)) <= 1e-3`.
6. **Angle Consistency:** `angle_deg` lies in `[0, 180)` and matches endpoints within `1e-2` degrees.
7. **Relationship Consistency:**
   - When `allowed == [independent]`, no pair violates `minimum_separation` (unless placement reports a warning/retry failure, which rejects the sample).
   - Every declared `endpoint_contact`, `intersection`, `near_contact`, or `overlap` satisfies its exact mathematical tolerance from Section 4.
8. **Perceptual Visibility:** Each primitive's color differs from `background_color` by at least `min_contrast` (in luminance or Euclidean RGB distance) and `opacity > 0`.
9. **Determinism Check:** Regenerating a sample with its recorded `seed` produces byte-identical (or pixel-exact) image output and identical JSON geometry.

### 8.2 Split-Level Hard Gates

1. **Manifest Consistency:** `manifest.count == len(manifest.samples)`, every referenced image and annotation exists, and no orphaned files exist.
2. **Zero Seed Collision:** All sample seeds are unique within a split and disjoint across `training`, `validation`, and `testing`.
3. **Distribution Sanity Report:** Record actual histograms of point counts, line counts, radii, thicknesses, lengths, angles, colors, and relationship counts in a generated `split_summary.json`. Warn if any configured bucket has zero samples.
4. **Visual Contact Sheet:** Save a 25-sample contact sheet (`<split>_contact_sheet.png`) overlaying explicit points (`+`), line segments (dashed centerline + endpoint markers), and intersections (`x`) for human sanity checks before training.

---

## 9. Minimal Implementation Path (After Stage 01B.1 Completes)

Keep existing Stage 01 / 01B.1 pipelines untouched while adding v2 support incrementally:

1. **GeoCore (`src/geometry/`):** Add `line.py` (`LineSegment2D`, `point_to_segment_distance`, `segment_intersection`, `generate_line_mask_heatmap`) — pure Python + NumPy, zero PyTorch dependency.
2. **GeoGenerator (`src/data/`):** Add v2 config-driven factory + relationship resolver + line rendering in `renderer.py`, outputting `schema_version: "2.0"`. Preserve v1 reader compatibility in `dataset.py` and `validator.py`.
3. **GeoMind (`src/models/`):** Keep `ConvEncoder` shared; add `LineHead` alongside `KeypointHeatmapHead` so one model family serves both `point` and `line` heads.
4. **GeoEvaluator (`src/evaluation/`):** Add line detection metrics (endpoint error, angle error, mask IoU, matched line precision/recall) and a multi-config regression runner for frozen `testing` splits.
5. **Monitor (`src/monitor/`):** Extend the Visual Prediction Inspector overlay to draw predicted vs. ground-truth line segments and relationship markers when present in annotations.

---

## 10. Current Baseline Status (Verified on Workspace)

- **Stage 01 (`D01` equivalent — Single Dot):** Completed (`experiments/stage_01/experiment_001/report.json`): `best_val_localization_error_px = 0.4031 px`, `precision = 1.0`, `recall = 1.0`, `pass_rate = 1.0`.
- **Stage 01B.1 (`D02` subset — 1–10 Black Dots, RGB):** Running (`experiments/stage_01b_1/experiment_001/status.json`): Epoch `6/20`, `best_val_score = 0.47 px` so far (`val_loss = 0.000135`).
