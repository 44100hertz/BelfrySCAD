# BelfrySCAD Language Extensions

BelfrySCAD implements the full OpenSCAD language plus several extensions in
`openscad_cpp_evaluator`. None of these are part of upstream OpenSCAD unless
noted. Use `supported_feature()` when a script must also run in upstream
OpenSCAD.

---

## Feature Detection (`$_SUPPORTED_FEATURE`, `$_BELFRYSCAD`, `supported_feature()`)

- `$_SUPPORTED_FEATURE` is `true` whenever `supported_feature()` exists (`undef` in upstream OpenSCAD).
- `$_BELFRYSCAD` holds the evaluator version as `[major, minor, patch]`.
- `supported_feature("name")` returns a non-zero integer level if supported, or `0` otherwise (safe for unknown names).
- Portable guard (silent in upstream OpenSCAD):
  ```openscad
  has_3d_offset = !is_undef($_SUPPORTED_FEATURE) && supported_feature("offset-3d");
  ```

Documented feature names:
`render-expr`, `render-module`, `polyhedron-vnf`, `separate-children`,
`minkowski-diff`, `sphere-styles`, `export-name`, `simplify-op`,
`expr-import`, `object-function`, `roof-op`, `discretization-by-error`,
`profile-time`, `alpha-wrap`, `export-as`, `offset-3d`.

---

## Geometry Inspection: `render()` in Expression Position & `render_module()`

- **Expression form (`render-expr`):**
  ```openscad
  g = render() { my_part(); };
  echo(g.volume, g.area, g.genus, g.boundingbox, g.dim);
  ```
  Builds children, measures them, returns an `object()` with `_type = "geom"`,
  `vertices`, `faces`, `volume`, `area`, `genus`, `boundingbox`, and `dim`,
  then **discards the geometry** (nothing is drawn).
  - **Gotchas:** `render` is a reserved keyword; the **braced form is required** (`obj = render() cube(1);` does not parse).
- **Function form (`render-module`):**
  ```openscad
  g = render_module("my_part", width=20);
  ```
  Same measurement object as a plain function call — parses cleanly in upstream
  OpenSCAD when guarded by `supported_feature("render-module")`.
- **Mesh round-trip (`polyhedron-vnf`):**
  `polyhedron()` and `polygon()` accept a `render()` geometry object directly;
  `polyhedron()` also accepts BOSL2's `[vertices, faces]` 2-list directly.

---

## Splicing Children: `children(separate=true)` (`separate-children`)

```openscad
module frame() {
    difference() children(separate=true);
}
```
Splices forwarded children into the surrounding block as individual statements
(so `difference()` subtracts children `1..n` from child `0`, `$children`
counts the spliced members, and `children(i)` indexes them). Accepted
positionally (`children([0:2], true)`) and with index/range selectors.
- **Gotcha:** Upstream OpenSCAD silently ignores unknown arguments on
  `children()`, producing different geometry without warning. Guard with
  `assert(!is_undef($_SUPPORTED_FEATURE) && supported_feature("separate-children"))`
  if portability matters.

---

## 3D `offset()` (`offset-3d`)

```openscad
offset(r=1, $fn=24) { my_solid(); }
offset(delta=0.4) { my_solid(); }
offset(delta=-0.4, chamfer=true) { my_solid(); }
```
Grows or shrinks a 3D solid along face normals: `delta=` keeps sharp edges,
`chamfer=true` flattens edges, `r=` rounds with a faceted ball controlled by
`$fn`/`$fa`/`$fs`. Upstream OpenSCAD ignores 3D children of `offset()`.

---

## Shrink-Wrapping & Mesh Repair: `alpha_wrap()` (`alpha-wrap`)

```openscad
alpha_wrap(alpha=2, offset=0.2) { messy_mesh(); }
alpha_wrap(alpha=2, offset=0.2, points=[[x,y,z], ...]);
```
Wraps children (including open `polyhedron()` meshes) or a 3D point cloud into
one closed, manifold solid, bridging gaps narrower than ~`2*alpha` and
offsetting outward by `offset`.
- **Gotcha:** Passing `points=` *together* with children is an error.

---

## Named Export Parts & Default Filename: `export_as()` & `$export_name`

- **`export_as("part_name") { ... }` (`export-as`):** Tags children as a named
  part in 3MF, OBJ, and AMF exports independent of color. Keep `export_as()`
  outside booleans/hulls/extrudes (those drop the name and warn).
- **`$export_name = "speaker_v2";` (`export-name`):** Sets the default filename
  in Export / Quick Export dialogs (pre-seeded with the script's basename).

---

## Inline Timing: `profile_time()` (`profile-time`)

```openscad
profile_time("port") { port(); }
pts = profile_time("path") build_path();
```
Prints `PROFILE: label: T ms (script S ms, geometry G ms)` via echo output.
Label is optional. `profile_time` is a reserved keyword.

---

## Additional Builtins & Modifiers

- **`object(key=val, ...)` (`object-function`):** First-class key/value objects (`is_object(x)`, dot access `x.key`).
- **`roof(method="voronoi")` (`roof-op`):** 3D roof/hipped extrusion from a 2D shape.
- **`sphere(r=..., style=...)` (`sphere-styles`):** Additional tessellation styles on `sphere()`.
- **Expression `import()` (`expr-import`)** and **`$fe` / discretization by error (`discretization-by-error`)**.
- **`simplify-op`** and **`minkowski-diff`** for mesh simplification / Minkowski difference workflows.
