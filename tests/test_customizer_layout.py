"""Customizer parameters wrap without clipping and occupy full horizontal space."""
import json
import subprocess
import sys

DRIVER = '''
import json, os, tempfile
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication, QLabel
app = QApplication([])
from belfryscad.settings import use_scratch_settings
use_scratch_settings(tempfile.mkdtemp(prefix="belfryscad-test-"), seed=False)
from belfryscad.window.customizer import CustomizerPane

src = """
/* [Dimensions] */
// Overall width of the mounting bracket in millimeters
width = 50; // [10:1:200]
// Wall thickness (minimum 1.2mm recommended for FDM)
wall = 2.5;
// Mounting hole style
hole_style = "countersunk"; // [plain:Plain Bore, countersunk:Countersunk M3, counterbore:Counterbore M3]
// Enable reinforcement ribs on the underside
add_ribs = true;
// Embossed label text for the front face
label_text = "BelfrySCAD";
// Font family and style
label_font = "Liberation Sans:style=Bold";
// Origin offset [X, Y, Z]
offset = [0.0, 0.0, 0.0]; // [-50:0.5:50]
"""

pane = CustomizerPane()
pane.show()
pane.set_source(src)

failures = []
for w in (220, 340, 480, 240):
    pane.resize(w, 650)
    app.processEvents()
    app.processEvents()
    page = pane._sections.widget()
    vp_w = pane._sections.viewport().width()
    if page.width() != vp_w:
        failures.append(f"w={w}: page width {page.width()} != viewport {vp_w}")
    expected_w = vp_w - 16  # 8px left + 8px right container margins
    for lbl in page.findChildren(QLabel):
        hfw = lbl.heightForWidth(lbl.width())
        if lbl.width() != expected_w:
            failures.append(f"w={w}: label {lbl.text()!r} width {lbl.width()} != {expected_w}")
        if lbl.height() != hfw:
            failures.append(f"w={w}: label {lbl.text()!r} height {lbl.height()} != hfw {hfw}")
    for name, ws in pane._widgets.items():
        for wid in ws:
            if wid.width() != expected_w:
                failures.append(f"w={w}: widget {name} width {wid.width()} != {expected_w}")
    # Check inner controls fill their wrapper width (no trailing stretch / cap)
    wall_w = pane._widgets["wall"][0]
    if wall_w._spin.width() != expected_w:
        failures.append(f"w={w}: number spin width {wall_w._spin.width()} != {expected_w}")
    combo_w = pane._widgets["hole_style"][0]
    if combo_w._combo.width() != expected_w:
        failures.append(f"w={w}: combo width {combo_w._combo.width()} != {expected_w}")
    vec_w = pane._widgets["offset"][0]
    vec_total = sum(s.width() for s in vec_w._spins) + 4 * (len(vec_w._spins) - 1)
    if abs(vec_total - expected_w) > 2:
        failures.append(f"w={w}: vector total width {vec_total} != {expected_w}")

print("RESULT" + json.dumps({"failures": failures}), flush=True)
from belfryscad.main import hard_exit; hard_exit(0)
'''


def test_customizer_parameters_full_width_and_no_text_clipping():
    r = subprocess.run([sys.executable, "-c", DRIVER], capture_output=True, text=True, timeout=120)
    line = next((l for l in r.stdout.splitlines() if l.startswith("RESULT")), None)
    assert line, r.stdout + r.stderr
    out = json.loads(line[6:])
    assert out["failures"] == [], out["failures"]
