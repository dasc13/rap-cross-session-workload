# verify_cogbci_v4.py -- check a COG-BCI version-4 download (Zenodo record 7413650) before use.
#   python src/verify_cogbci_v4.py <COG-BCI_v4 folder>
# 1. every file present, MD5 = Zenodo v4 value;  2. flags archives whose sizes are suspiciously close
# (the v1 release had eight IDs -- 18-24, 27 -- carrying one recording, with archives within ~6 kB).
# Writes cogbci_v4_manifest.csv (name, bytes, md5, sha256, status) into the download folder.
import os, sys, hashlib, csv, itertools

V4 = {
 "sub-01.zip": "23f1f74cced86b40a0a956c67bba74fb", "sub-02.zip": "f3f0b80c9752494c7e0eaba2b5cba63b",
 "sub-03.zip": "3120766d0e2d65ef0299980381f4aa3e", "sub-04.zip": "613ae1a3937261ba07ff239f80f6ebf9",
 "sub-05.zip": "9395a89068a247dc1f28bee677a2522d", "sub-06.zip": "da029812690e0e352d7b4a3f2f3231f3",
 "sub-07.zip": "1c7778dd78b514108d20c39bd13f83b0", "sub-08.zip": "3ddf5876b2ed252d7210be6bb5c54b79",
 "sub-09.zip": "84e52f812865cc500f3c8d39b82a3d5f", "sub-10.zip": "3470c8890aa6ae5bd684c2a4127554f8",
 "sub-11.zip": "c63aab36869315fa7303c76c4bfaa0e6", "sub-12.zip": "7fda5b987eb6374a257b142b839fcd28",
 "sub-13.zip": "f0b00c46f9f2c6088e4d9a8b0affea81", "sub-14.zip": "03e164e277d89070c30fa59424cd78c4",
 "sub-15.zip": "1fd226373725dc3783d33a8c62ed06d6", "sub-16.zip": "0dbab52411a3d8c2a07f7b2d749039c9",
 "sub-17.zip": "1c81adb20356f3f1429df7d0dd7bb914", "sub-18.zip": "76999fc70c7fd2d9ddbd9138deb14f8d",
 "sub-19.zip": "fe9b49a82ce7c4b0fadb2b9e7900bb65", "sub-20.zip": "6db83600139c2d075e96593d1a692ff1",
 "sub-21.zip": "34a1bb2d9f95e5c7664c0fd6c2f00333", "sub-22.zip": "4cfd73876a2de9b87a381260d750900d",
 "sub-23.zip": "e2cdcf884ca801b10951a2ede52d53cb", "sub-24.zip": "b3af9f114daa6f8a6022db580e9e012c",
 "sub-25.zip": "bbe75eb0758ff331f0807b242ee3119c", "sub-26.zip": "e650edc8edcbbb295f3fa49f0bc9c62d",
 "sub-27.zip": "0751c82f0cbeb2ee07e8ecec66d2797c", "sub-28.zip": "4d3862026ba6775f29b68a0c2b32e5f7",
 "sub-29.zip": "cfee23041f75b86b9e7d6f671c633287",
 "notebook.mat": "aed8373beb94cd719eb37c49d4fa0d54", "KSS.txt": "e44478cb22f7520daa88ca418f4e2a92",
 "RSME.txt": "ab2ac797cd82b3ea3e20321ce6c86c29", "COG-BCI_info.pdf": "cecae8707280dc2251b8ca6c48a7302d",
 "triggerlist.txt": "6c3b173794158d0a3298ad602e162b7a",
}

def hashes(p):
    m, s = hashlib.md5(), hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            m.update(b); s.update(b)
    return m.hexdigest(), s.hexdigest()

d = sys.argv[1] if len(sys.argv) > 1 else "."
rows, bad = [], 0
for name in sorted(V4):
    p = os.path.join(d, name)
    if not os.path.exists(p):
        print(f"{name:18s} MISSING"); bad += 1; rows.append([name, "", "", "", "MISSING"]); continue
    md5, sha = hashes(p)
    ok = md5 == V4[name]
    bad += not ok
    st = "ok" if ok else "MD5 MISMATCH"
    print(f"{name:18s} {os.path.getsize(p):>13,d}  {st}")
    rows.append([name, os.path.getsize(p), md5, sha, st])
with open(os.path.join(d, "cogbci_v4_manifest.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["file", "bytes", "md5", "sha256", "status"]); w.writerows(rows)

sizes = {r[0]: r[1] for r in rows if r[0].startswith("sub-") and r[1] != ""}
close = [(a, b, abs(sizes[a] - sizes[b])) for a, b in itertools.combinations(sorted(sizes), 2) if abs(sizes[a] - sizes[b]) < 20000]
print("\nArchive pairs within 20 kB of each other (possible duplicate recordings):")
print("  none" if not close else "\n".join(f"  {a} ~ {b}  ({d_:,} bytes apart)" for a, b, d_ in close))
print(f"\n{len(V4) - bad}/{len(V4)} files verified" + ("" if bad == 0 else f"; {bad} missing or mismatched"))
