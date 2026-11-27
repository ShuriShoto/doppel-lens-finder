"""Standalone, offline copy of the grading page: stamps embedded, grades kept in the browser,
Export downloads a CSV. No Claude account or network needed. Contains no answer key and no grades.

    python make_offline_grading.py <grading_page_dir> <out_html> [n_items round id_prefix]

Defaults reproduce round 1 (40 items, G01..G40).
"""
import base64
import json
import os
import sys

src_dir, out = sys.argv[1:3]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 40
ROUND = sys.argv[4] if len(sys.argv) > 4 else "1"
PREFIX = sys.argv[5] if len(sys.argv) > 5 else "G"
with open(os.path.join(src_dir, "index.html"), encoding="utf-8") as f:
    h = f.read()


def sub(old, new):
    global h
    assert h.count(old) == 1, (h.count(old), old[:70])
    h = h.replace(old, new)


imgs = {}
for gid in [f"{PREFIX}{i:02d}" for i in range(1, N + 1)]:
    for tag in ("std", "faint"):
        with open(os.path.join(src_dir, "stamps", f"{gid}_{tag}.png"), "rb") as f:
            imgs[f"{gid}_{tag}"] = "data:image/png;base64," + base64.b64encode(f.read()).decode()

# Header: the grader types their name; it goes into the exported file name and CSV.
sub('<span class="pill" id="who">Loading…</span>',
    '<label class="pill" for="grader" style="display:flex;gap:6px;align-items:center">Your name '
    '<input id="grader" autocomplete="name" style="font:inherit;border:0;background:transparent;color:var(--ink);width:9em" '
    'placeholder="e.g. Vihaan"></label>')
sub('<div class="banner" id="localNote" hidden>Your grades are saved in this browser only. When you finish, use <b>Export grades (CSV)</b> and send the file to Manan.</div>',
    '<div class="banner" id="localNote">Your grades are saved in this browser as you go, so you can close it and come back. '
    f'When all {N} are done, click <b>Export grades (CSV)</b> at the bottom and send that file to Manan.</div>')
h = h.replace('$("imgStd").src = "stamps/" + id + "_std.png";', '$("imgStd").src = IMG[id + "_std"];')
h = h.replace('$("imgFaint").src = "stamps/" + id + "_faint.png";', '$("imgFaint").src = IMG[id + "_faint"];')
h = h.replace('img.src = "stamps/" + id + "_std.png";', 'img.src = IMG[id + "_std"];')
assert "stamps/" not in h.split("<script>")[1], "an image path was not replaced"
sub(f'const LS = "glass-grading-round{ROUND}";', f'const LS = "glass-grading-round{ROUND}-offline";\n  const IMG = ' + json.dumps(imgs) + ';')

# Export: an ordinary browser download, with the grader's name.
start = h.index('  $("export").addEventListener("click", async () => {')
end = h.index('  buildStrip(); loadLocal(); render();')
h = h[:start] + '''  $("export").addEventListener("click", () => {
    const who = ($("grader").value || "").trim();
    const esc = (s) => '"' + String(s || "").replace(/"/g, '""') + '"';
    const csv = "id,grade,note,grader\\n" + IDS.map((id) => [id, state.grades[id] || "", esc(state.notes[id]), esc(who)].join(",")).join("\\n") + "\\n";
    const name = "glass-grades-round__ROUND__" + (who ? "-" + who.replace(/[^A-Za-z0-9]+/g, "_") : "") + ".csv";
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    a.download = name; document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000);
    const n = IDS.filter((k) => state.grades[k]).length;
    $("status").textContent = "Downloaded " + name + (n < __N__ ? " (" + (__N__ - n) + " still ungraded)." : ". Send it to Manan.");
  });
  $("grader").addEventListener("input", () => { try { localStorage.setItem(LS + "-name", $("grader").value); } catch (e) {} });
  try { $("grader").value = localStorage.getItem(LS + "-name") || ""; } catch (e) {}

'''.replace("__ROUND__", ROUND).replace("__N__", str(N)) + h[end:]

# No Claude runtime: browser storage only.
start = h.index('  (async () => {\n    const user = await window.claude?.use?.("user");')
end = h.index('})();\n</script>')
h = h[:start] + '  mode = "local"; setSave(Object.keys(state.grades).length ? "Saved in this browser" : "Not saved yet", "warn");\n' + h[end:]
assert "claude" not in h.split("<script>")[1].lower(), "Claude runtime reference left"

doc = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
       '<meta name="viewport" content="width=device-width,initial-scale=1"></head><body>' + h + '</body></html>')
with open(out, "w", encoding="utf-8") as f:
    f.write(doc)
print(out, round(os.path.getsize(out) / 1e6, 2), "MB")
