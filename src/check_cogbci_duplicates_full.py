# check_cogbci_duplicates_full.py -- compare EVERY EEG data file (.fdt) of every subject, straight from
# the zip archives, and report which subject IDs share which recordings, block by block.
#   python src/check_cogbci_duplicates_full.py <COG-BCI_v4 folder> [<COG-BCI_v1 folder>]
# Output: per-pair summary "subA = subB: n of m blocks identical", plus a CSV of every block hash
# (cogbci_block_hashes.csv) in the first folder. Reads every archive fully: allow ~10-20 min per release.
import os, sys, re, glob, zipfile, hashlib, csv, itertools
from collections import defaultdict

rows = []
for folder in sys.argv[1:]:
    tag = os.path.basename(os.path.normpath(folder))
    for z in sorted(glob.glob(os.path.join(folder, "sub-*.zip"))):
        sub = os.path.basename(z)[:-4]
        with zipfile.ZipFile(z) as zf:
            for n in sorted(zf.namelist()):
                m = re.search(r"ses-(S\d)/eeg/([^/]+)\.fdt$", n, re.I)
                if not m:
                    continue
                h = hashlib.md5()
                with zf.open(n) as f:
                    for b in iter(lambda: f.read(1 << 22), b""):
                        h.update(b)
                rows.append((tag, sub, m.group(1), m.group(2), zf.getinfo(n).file_size, h.hexdigest()))
        print(f"{tag}/{sub}: {sum(1 for r in rows if r[0] == tag and r[1] == sub)} data files hashed", flush=True)

with open(os.path.join(sys.argv[1], "cogbci_block_hashes.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["release", "subject", "session", "block", "bytes", "md5"]); w.writerows(rows)

for tag in dict.fromkeys(r[0] for r in rows):
    blocks = defaultdict(dict)                       # subject -> {(session, block): md5}
    for r in rows:
        if r[0] == tag:
            blocks[r[1]][(r[2], r[3])] = r[5]
    print(f"\n== {tag}: subjects sharing any identical data file ==")
    found = False
    for a, b in itertools.combinations(sorted(blocks), 2):
        shared = set(blocks[a].values()) & set(blocks[b].values())
        if shared:
            found = True
            same_pos = sum(1 for k in blocks[a] if blocks[b].get(k) == blocks[a][k])
            print(f"  {a} = {b}: {len(shared)} identical data files ({same_pos} in the same session/block); "
                  f"{a} has {len(blocks[a])}, {b} has {len(blocks[b])}")
    if not found:
        print("  none")
