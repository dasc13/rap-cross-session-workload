# check_cogbci_duplicates.py -- find COG-BCI subject IDs that carry the same EEG recording.
# Reads one data file per subject straight from the zip archives (nothing is extracted) and groups
# identical files by MD5. Pass one or more folders of sub-XX.zip archives, e.g.
#   python src/check_cogbci_duplicates.py <COG-BCI_v4 folder> <COG-BCI_v1 folder>
# Optional: --block zeroBACK --session S1 (default) chooses which recording block is compared.
import os, sys, re, glob, zipfile, hashlib, argparse
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("folders", nargs="+")
ap.add_argument("--block", default="zeroBACK")
ap.add_argument("--session", default="S1")
a = ap.parse_args()

groups = defaultdict(list)
for folder in a.folders:
    tag = os.path.basename(os.path.normpath(folder))
    for z in sorted(glob.glob(os.path.join(folder, "sub-*.zip"))):
        sub = os.path.basename(z)[:-4]
        with zipfile.ZipFile(z) as zf:
            names = zf.namelist()
            pat = re.compile(rf"ses-{a.session}/eeg/{a.block}\.(fdt|set)$", re.I)
            hits = sorted([n for n in names if pat.search(n)], key=lambda n: not n.lower().endswith(".fdt"))
            if not hits:
                print(f"{tag}/{sub}: no {a.session}/{a.block} file found"); continue
            m = hashlib.md5()
            with zf.open(hits[0]) as f:
                for b in iter(lambda: f.read(1 << 22), b""):
                    m.update(b)
            h = m.hexdigest()
            kind = hits[0].rsplit(".", 1)[1]
            print(f"{tag}/{sub}  {kind}  {zf.getinfo(hits[0]).file_size:>12,d}  {h[:16]}")
            groups[h].append(f"{tag}/{sub}")

print("\nIdentical recordings (same data file under more than one ID):")
dups = [v for v in groups.values() if len(v) > 1]
print("  none" if not dups else "\n".join("  " + ", ".join(v) for v in dups))
print("\nNote: if the comparison used .set files (data stored inside the header file), different subject"
      " names in the header make even identical recordings hash differently; .fdt files compare the samples only.")
