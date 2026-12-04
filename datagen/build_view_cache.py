"""Build the image cache of one view before a training (CPU only), with the cache code of the unmodified train.py.
Usage: python build_view_cache.py VIEW_DIR [PROCS 6]"""
import glob, os, sys
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "RL_project"))
import npz_image_cache as nic
data = sys.argv[1].rstrip("/"); procs = int(sys.argv[2]) if len(sys.argv) > 2 else 6
cache = nic.get_cache_dir(data)
def one(p):
    nic.ensure_episode_image_cache(p, data, cache); return 1
if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(data, "task*", "episode_*.npz")))
    with Pool(procs) as pool: n = sum(pool.imap_unordered(one, files, chunksize=8))
    print("episodes", n, "cache", cache)
