#!/usr/bin/env python3
"""Build a folder for `train.py --data` from one list of views/. Standard library only.

Usage:
  python make_view.py views/base_R0.txt OUT_DIR            # links (default)
  python make_view.py views/rec5A.txt OUT_DIR --copy       # real copies
  python make_view.py views/near.txt OUT_DIR --root DIR    # DIR = folder that holds task00 ... task09

The list has one `taskXX/episode_NNNN.npz` per line. OUT_DIR gets taskXX/episode_0000.npz, 0001, ... in the order
of the list. OUT_DIR/view_members.txt records which file of this dataset each new file is.
"""
import argparse, os, shutil, sys

ap = argparse.ArgumentParser()
ap.add_argument("list_file"); ap.add_argument("out_dir")
ap.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)))
ap.add_argument("--copy", action="store_true", help="copy the files (default: symbolic links)")
a = ap.parse_args()

members = [l.strip() for l in open(a.list_file) if l.strip()]
if len(set(members)) != len(members):
    sys.exit("the list has a duplicate line")
missing = [m for m in members if not os.path.isfile(os.path.join(a.root, m))]
if missing:
    sys.exit(f"{len(missing)} files are not in {a.root}, first: {missing[0]}")
if os.path.exists(a.out_dir):
    sys.exit(f"{a.out_dir} exists")

count, rows = {}, []
for m in members:
    task = m.split("/")[0]
    k = count.get(task, 0); count[task] = k + 1
    name = f"{task}/episode_{k:04d}.npz"
    dst = os.path.join(a.out_dir, name)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    src = os.path.realpath(os.path.join(a.root, m))
    if a.copy:
        shutil.copyfile(src, dst)
    else:
        os.symlink(src, dst)
    rows.append(f"{name}\t{m}")
with open(os.path.join(a.out_dir, "view_members.txt"), "w") as f:
    f.write("\n".join(rows) + "\n")
print(a.out_dir, {t: count[t] for t in sorted(count)}, "total", len(members))
