# cogbci_duplicate_report.py -- per-subject duplication report for COG-BCI version 1 (Zenodo 6874129),
# with the version-4 status alongside, for sharing with the dataset authors.
# Input: cogbci_block_hashes.csv written by check_cogbci_duplicates_full.py (MD5 of every .fdt file in both releases).
#   python src/cogbci_duplicate_report.py <COG-BCI_v4 folder>\cogbci_block_hashes.csv doc\COGBCI_v1_duplicate_report.csv
import sys, csv
from collections import defaultdict

V1_ZIP_MD5 = {  # published MD5 of each archive, Zenodo record 6874129 (version 1)
 1: "becd2fb862fff84973a1d136fcb03262", 2: "55aa94b478d2227dd1edd924929b60b6", 3: "0b08b56167be7962e76d8fb0d7653d5a",
 4: "d915c55728bc9bf53dcee1fe36c858fd", 5: "0559cbad525fc9be0722a7cce3e40b22", 6: "38f78d1ec6b4cf05d2de169381ce7cde",
 7: "8ce933dc96be4d6ebb0802e403ea8d3f", 8: "ebe7f2539e397eb61a8ccc53ff289bf6", 9: "307ea98941c7d74aaefdbe3b35c734ac",
 10: "2cc76e124dda3e44c59027beb2c3ec9b", 11: "ffd1a0d489b972789d30b4ec3bf19ae5", 12: "3b6e43f236f42ea6c2c0e2f508368e87",
 13: "d817b3dbcad87635129388ed0ecfc125", 14: "9a45f03db5d7e9f307936eea426b0fa5", 15: "3cdce5d31697db36e9053cbed02e48e1",
 16: "b2850e6e3f939ee0af5e536a9bda9311", 17: "22717dfcdb9572e2d7f37667bd243961", 18: "7ee34bd3b1de28642d3ebbf364079ed1",
 19: "9859a8110cffbffa7f396ca4197af668", 20: "e8342960b91b7064a52b92ea8c2a3140", 21: "8aa793eb5bd3a1f3b31b9310f8e1ed72",
 22: "da0b4a52b0bd9859757e40318a421c8a", 23: "3531ca73cb372e2fd5f7e4972d5a7e53", 24: "b76fc1c461cf266c2a1cba235b0f3f4f",
 25: "53b303d69e61dc1af5a4fa08a47b72f0", 26: "622732a017492dd1b4fcc1ac86dc3f27", 27: "872a06d4c66e531d14eb66d780ec62cc",
 28: "91ae88774cbd3273f3936b428e913364", 29: "c67bd59a470c387a667492814244b18a"}

src, out = sys.argv[1], sys.argv[2]
files = defaultdict(lambda: defaultdict(dict))          # release -> subject id -> (session, block) -> md5
with open(src, newline="") as f:
    for r in csv.DictReader(f):
        rel = "v4" if r["release"].endswith("_v4") else "v1"
        files[rel][int(r["subject"][4:])][(r["session"], r["block"])] = r["md5"]

def overlaps(rel, s):
    """other subjects in the same release sharing data files with s: {other: [(session, block), ...]}"""
    mine = files[rel][s]; res = {}
    for o, theirs in files[rel].items():
        if o == s: continue
        shared = sorted(k for k in mine if theirs.get(k) == mine[k])
        if shared: res[o] = shared
    return res

# recording groups in v1: subjects identical in every file get one label
groups, label = {}, iter("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
for s in sorted(files["v1"]):
    if s in groups: continue
    full = [o for o, sh in overlaps("v1", s).items() if len(sh) == len(files["v1"][s]) == len(files["v1"][o])]
    if full:
        g = next(label)
        for x in [s] + full: groups[x] = g

v1_all = {h for d in files["v1"].values() for h in d.values()}
rows = []
for s in sorted(files["v1"]):
    n = len(files["v1"][s]); ov = overlaps("v1", s)
    ident = [o for o, sh in ov.items() if len(sh) == n]
    part = {o: sh for o, sh in ov.items() if len(sh) < n}
    sessions = sorted({k[0] for sh in part.values() for k in sh})
    if ident:
        status = f"DUPLICATE: identical to ID(s) {', '.join(map(str, sorted(ident)))} in all {n} EEG data files"
    elif part:
        status = "PARTIAL DUPLICATE: shares " + "; ".join(f"{len(sh)} of {n} files with ID {o}" for o, sh in sorted(part.items()))
    else:
        status = "unique"
    # version 4
    v4 = files["v4"].get(s, {})
    if not v4:
        v4s = "not checked"
    else:
        same_v1 = sum(1 for k, h in v4.items() if files["v1"][s].get(k) == h)
        ov4 = overlaps("v4", s)
        in_v1 = sum(1 for h in v4.values() if h in v1_all)
        if same_v1 == len(v4) and not ov4: v4s = "same data as v1; unique in v4"
        elif same_v1 == len(v4): v4s = "same data as v1; shares files with v4 ID(s) " + ", ".join(f"{o} ({len(sh)} files)" for o, sh in sorted(ov4.items()))
        elif in_v1 == 0 and not ov4: v4s = "new data in v4 (no file occurs in v1); unique in v4"
        else: v4s = f"changed in v4 ({in_v1} of {len(v4)} files occur in v1)" + ("; shares files with v4 ID(s) " + ", ".join(f"{o} ({len(sh)})" for o, sh in sorted(ov4.items())) if ov4 else "")
    rows.append({"subject_id": f"sub-{s:02d}", "v1_archive_md5_published": V1_ZIP_MD5.get(s, ""),
                 "eeg_data_files_checked": n, "v1_recording_group": groups.get(s, ""),
                 "v1_identical_to": " ".join(f"sub-{o:02d}" for o in sorted(ident)),
                 "v1_partial_overlap_with": " ".join(f"sub-{o:02d}" for o in sorted(part)),
                 "v1_partial_overlap_files": "; ".join(f"sub-{o:02d}: " + ", ".join(f"{a}/{b}" for a, b in sh) for o, sh in sorted(part.items())),
                 "v1_partial_overlap_sessions": " ".join(sessions),
                 "v1_status": status, "v4_status": v4s})

with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"wrote {out}: {len(rows)} subjects")
for r in rows:
    if r["v1_status"] != "unique": print(f"  {r['subject_id']}: {r['v1_status']}  | v4: {r['v4_status']}")
