"""Build a training view (links) from a mix list.
Usage: python make_mix_view.py LIST.tsv OUT_DIR --ours PIPER_GEN_TEAM_DIR --theirs ROOT_EPISODES_DIR
LIST.tsv columns: view path, source set (ours | theirs), source path relative to the set folder.
ours = the folder piper_gen_team/ of the repo; theirs = the repo root that holds task00/ ... task09/ (episode_0050 to 0199)."""
import argparse, os
ap = argparse.ArgumentParser(); ap.add_argument("list"); ap.add_argument("out"); ap.add_argument("--ours", required=True); ap.add_argument("--theirs", required=True)
a = ap.parse_args(); root = {"ours": os.path.abspath(a.ours), "theirs": os.path.abspath(a.theirs)}; n = 0
for line in open(a.list):
    view, which, src = line.rstrip("\n").split("\t"); s = os.path.join(root[which], src)
    if not os.path.isfile(s): raise SystemExit(f"missing source: {s}")
    d = os.path.join(a.out, view); os.makedirs(os.path.dirname(d), exist_ok=True); os.symlink(s, d); n += 1
print(n, "links in", a.out)
