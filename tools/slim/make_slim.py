"""Make a slim model.py for the submission: the TA part unchanged, then only the definitions that one registered model needs.
   python3 make_slim.py <model.py> <TA model.py> <registered name> <out.py> [--sched-steps N]
The TA part = the lines of <model.py> up to the marker "# Add new models below here"; the script checks it against <TA model.py>.
No torch is needed: the script works on the syntax tree."""
import ast
import re
import sys

src_path, ta_path, target, out_path = sys.argv[1:5]
sched = int(sys.argv[sys.argv.index("--sched-steps") + 1]) if "--sched-steps" in sys.argv else None
src = open(src_path).read()
lines = src.splitlines(True)
tree = ast.parse(src)
marker = next(i for i, l in enumerate(lines) if l.startswith("# Add new models below here"))

# top-level definitions after the marker: name -> (first line incl. decorators and comment block above, last line, node)
defs, order = {}, []
body = [n for n in tree.body if n.lineno - 1 > marker]
prev_end = marker + 2            # the line after the marker's closing rule
for n in body:
    start = min([n.lineno] + [d.lineno for d in getattr(n, "decorator_list", [])]) - 1
    names = [n.name] if isinstance(n, (ast.ClassDef, ast.FunctionDef)) else \
        [t.id for t in getattr(n, "targets", []) if isinstance(t, ast.Name)] or [f"_stmt{n.lineno}"]
    for nm in names:
        defs[nm] = (prev_end, n.end_lineno, n)
    order.append(names[0])
    prev_end = n.end_lineno

reg = {}
for n in body:
    for d in getattr(n, "decorator_list", []):
        if isinstance(d, ast.Call) and getattr(d.func, "id", "") == "register_model":
            reg[d.args[0].value] = n.name
need, todo = set(), [reg[target]]
while todo:
    nm = todo.pop()
    if nm in need or nm not in defs:
        continue
    need.add(nm)
    todo += [x.id for x in ast.walk(defs[nm][2]) if isinstance(x, ast.Name)] + \
            [x.value.id for x in ast.walk(defs[nm][2]) if isinstance(x, ast.Attribute) and isinstance(x.value, ast.Name)]

head = "".join(lines[:marker + 2])
ta = open(ta_path).read()
extra = [l for l in head.splitlines() if l not in ta.splitlines()]
print("lines of the head that are not in the TA file:", extra)
out = [head.rstrip("\n") + "\n"]
for nm in order:
    if nm in need:
        a, b, node = defs[nm]
        seg = "".join(lines[a:b])
        if nm != reg[target]:    # only the submitted class stays registered
            seg = re.sub(r'^@register_model\("[^"]+"\)\n', "", seg, flags=re.M)
        out.append("\n\n" + seg.strip("\n") + "\n")
text = "".join(out)
if sched is not None:
    cls = reg[target]
    i = text.index(f"class {cls}(")
    assert "sched_steps" not in text[i:], "the class sets sched_steps already; edit by hand"
    # the class body ends at the end of the file: append the attribute there
    text = text.rstrip("\n") + f"\n\n    sched_steps = {sched}   # steps of the cosine schedule of the submitted run (epochs x steps per epoch)\n"
compile(text, out_path, "exec")
open(out_path, "w").write(text)
print("kept:", [nm for nm in order if nm in need])
print("dropped:", [nm for nm in order if nm not in need])
print("lines:", len(lines), "->", text.count("\n"))
