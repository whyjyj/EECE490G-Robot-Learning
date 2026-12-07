#!/bin/bash
# Move one raw-data folder from /path/to/data_disk to /path/to/data_disk2 and leave a link at the old path (approved by the user on 2026-12-01 via the coordinator).
# Steps: copy, compare the checksums of all files, rename the old folder aside, link, read one file through the link, remove the old folder.
# Usage: relocate_raw.sh NAME      Log: logs/relocate_raw.log      Do not run it while a training start or a cache build reads NAME.
set -u
N=$1; A=/path/to/data/piper_gen; B=/path/to/data2/piper_gen; L=/path/to/EECE490G-Robot-Learning/datagen/logs/relocate_raw.log
say() { echo "$(date '+%F %T') $N: $*" | tee -a $L; }
[ -d $A/$N ] && [ ! -L $A/$N ] || { say "not a real folder on /path/to/data_disk; nothing done"; exit 1; }
[ ! -e $B/$N ] || { say "target exists on /path/to/data_disk2; nothing done"; exit 1; }
say "start, size $(du -sh $A/$N | cut -f1), /path/to/data_disk free $(df -BG --output=avail /path/to/data_disk | tail -1)"
cp -a $A/$N $B/$N.copying || { say "copy failed"; exit 1; }
(cd $A/$N && find . -type f -print0 | sort -z | xargs -0 sha256sum) > /tmp/reloc_$N.a
(cd $B/$N.copying && find . -type f -print0 | sort -z | xargs -0 sha256sum) > /tmp/reloc_$N.b
if ! cmp -s /tmp/reloc_$N.a /tmp/reloc_$N.b || [ ! -s /tmp/reloc_$N.a ]; then say "CHECKSUM MISMATCH; the copy stays as $B/$N.copying, the original is untouched"; exit 1; fi
say "checksums equal for $(wc -l < /tmp/reloc_$N.a) files (sha256 of the list: $(sha256sum < /tmp/reloc_$N.a | cut -c1-16))"
mv $B/$N.copying $B/$N && mv $A/$N $A/$N.old_reloc && ln -s $B/$N $A/$N || { say "rename or link failed"; exit 1; }
F=$(find $A/$N/ -name "*.npz" | head -1)
/path/to/EECE490G-Robot-Learning/.venv/bin/python -c "import numpy as np,sys; d=np.load(sys.argv[1]); print(d['action'].shape)" "$F" > /dev/null 2>&1 || { say "read through the link failed; old folder kept as $A/$N.old_reloc"; exit 1; }
rm -rf $A/$N.old_reloc
say "done, link $A/$N -> $B/$N, /path/to/data_disk free $(df -BG --output=avail /path/to/data_disk | tail -1)"
