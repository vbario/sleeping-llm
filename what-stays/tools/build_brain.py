"""Pack the "Brain for Blender" meshes (A. Winkler, CC BY-SA 3.0) into one binary for the app.

    python build_brain.py <dir with pial_Full_obj/ and subcortical_obj/> <out.bin>

Layout (little endian):
    u32 magic 'BRN1', u32 nParts
    per part:  16 bytes name, u32 nVerts, u32 nIndices
               nVerts * (float3 pos, float3 normal, float depth)     28 bytes
               nIndices * u32
Coordinates: FreeSurfer RAS millimetres -> x right, y up, z backwards, scaled so the
cerebrum spans about 2 units front to back.
"""
import struct
import sys
from pathlib import Path

import numpy as np

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
PARTS = [
    ("cortex.L", "pial_Full_obj/lh.pial.obj", 0),
    ("cortex.R", "pial_Full_obj/rh.pial.obj", 0),
    ("cerebellum.L", "subcortical_obj/Left-Cerebellum-Cortex.obj", 3),
    ("cerebellum.R", "subcortical_obj/Right-Cerebellum-Cortex.obj", 3),
    ("brainstem", "subcortical_obj/Brain-Stem.obj", 12),
    ("hippocampus.L", "subcortical_obj/Left-Hippocampus.obj", 14),
    ("hippocampus.R", "subcortical_obj/Right-Hippocampus.obj", 14),
    ("amygdala.L", "subcortical_obj/Left-Amygdala.obj", 14),
    ("amygdala.R", "subcortical_obj/Right-Amygdala.obj", 14),
    ("thalamus.L", "subcortical_obj/Left-Thalamus-Proper.obj", 14),
    ("thalamus.R", "subcortical_obj/Right-Thalamus-Proper.obj", 14),
]


def load(path):
    vs, fs = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith("v "):
                vs.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                fs.append([int(t.split("/")[0]) - 1 for t in line.split()[1:4]])
    return np.array(vs, np.float64), np.array(fs, np.int64)


def neighbour_mean(v, f, w):
    """Mean of each vertex's neighbours, via directed edge sums."""
    acc = np.zeros_like(v)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        for i, j in ((a, b), (b, a)):
            for k in range(3):
                acc[:, k] += np.bincount(f[:, i], v[f[:, j], k], len(v))
    return acc / w[:, None]


def degree(f, n):
    w = np.zeros(n)
    for i in range(3):
        w += 2 * np.bincount(f[:, i], minlength=n)
    return np.maximum(w, 1)


def taubin(v, f, w, n):
    for _ in range(n):
        v = v + 0.5 * (neighbour_mean(v, f, w) - v)
        v = v - 0.53 * (neighbour_mean(v, f, w) - v)
    return v


def normals(v, f):
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for i in range(3):
        for k in range(3):
            n[:, k] += np.bincount(f[:, i], fn[:, k], len(v))
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


parts = []
for name, rel, smooth in PARTS:
    v, f = load(SRC / rel)
    w = degree(f, len(v))
    if smooth:
        v = taubin(v, f, w, smooth)
    v = np.stack([v[:, 0], v[:, 2], -v[:, 1]], axis=1)      # proper rotation, no mirror
    n = normals(v, f)
    # outward check: normals should point away from the centroid on average
    if ((v - v.mean(0)) * n).sum(1).mean() < 0:
        f = f[:, ::-1]
        n = -n
    # sulcal depth: how far a vertex sits below a heavily smoothed version of its surface
    s = v.copy()
    for _ in range(60 if name.startswith("cortex") else 12):
        s = s + 0.6 * (neighbour_mean(s, f, w) - s)
    depth = ((s - v) * n).sum(1)
    lo, hi = np.percentile(depth, [2, 98])
    depth = np.clip((depth - lo) / (hi - lo + 1e-9), 0, 1)
    parts.append([name, v, n, depth, f])
    print(f"{name:15s} v {len(v):7d}  f {len(f):7d}  bbox {v.min(0).round(1)} .. {v.max(0).round(1)}")

allv = np.concatenate([p[1] for p in parts if p[0].startswith("cortex")])
centre = (allv.min(0) + allv.max(0)) / 2
scale = 2.0 / (allv.max(0) - allv.min(0))[2]
print("centre", centre.round(2), "scale", round(scale, 5))

with open(OUT, "wb") as fh:
    fh.write(struct.pack("<4sI", b"BRN1", len(parts)))
    for name, v, n, d, f in parts:
        fh.write(struct.pack("<16sII", name.encode(), len(v), f.size))
        buf = np.concatenate([(v - centre) * scale, n, d[:, None]], axis=1).astype("<f4")
        fh.write(buf.tobytes())
        fh.write(f.astype("<u4").tobytes())
print("wrote", OUT, OUT.stat().st_size // 1024, "KB")
