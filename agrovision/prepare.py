"""Fetch pinned source images and build a grouped, audited manifest."""
import argparse
import csv
import hashlib
import io
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

PV = "spMohanty/PlantVillage-Dataset"
PD = "pratikkayal/PlantDoc-Dataset"
REVISIONS = {PV: "7f7ecc7e1eaca78107e3affe7cb5abd9427e139a",
             PD: "5467f6012d78d1c446145d5f582da6096f852ae8"}
LABELS = {
    "Corn_(maize)___Common_rust_": "Corn rust leaf",
    "Corn_(maize)___Northern_Leaf_Blight": "Corn leaf blight",
    "Corn_(maize)___healthy": "",
    "Tomato___Early_blight": "Tomato Early blight leaf",
    "Tomato___Late_blight": "Tomato leaf late blight",
    "Tomato___healthy": "Tomato leaf",
}
SEED = 42


def fetch(url, target):
    if target.exists() and target.stat().st_size:
        return target.read_bytes()
    for attempt in range(3):
        try:
            with urlopen(url, timeout=20) as response:
                data = response.read()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            return data
        except OSError:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def raw(repo, path):
    return f"https://raw.githubusercontent.com/{repo}/{REVISIONS[repo]}/{quote(path)}"


def entries(repo, root, name):
    url = f"https://api.github.com/repos/{repo}/git/trees/{REVISIONS[repo]}?recursive=1"
    return json.loads(fetch(url, root / f"{name}-tree.json"))["tree"]


def main():
    from PIL import Image, ImageOps

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--cap", type=int, default=240, help="PlantVillage images sampled per class")
    args = parser.parse_args()
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    leafmap = json.loads(fetch(raw(PV, "leaf-map.json"), root / "leaf-map.json"))
    jobs = []
    inventory = {}
    for repo, source in [(PV, "pv"), (PD, "pd")]:
        tree = entries(repo, root, source)
        for label, external_label in LABELS.items():
            label_folder = label if source == "pv" else external_label
            candidates = tree
            if source == "pv":
                folder = f"raw/color/{label}"
                sha = next((e["sha"] for e in tree if e["path"] == folder), None)
                if sha is None:
                    color_sha = next(e["sha"] for e in tree if e["path"] == "raw/color")
                    url = f"https://api.github.com/repos/{PV}/git/trees/{color_sha}"
                    color = json.loads(fetch(url, root / "pv-color-tree.json"))["tree"]
                    sha = next(e["sha"] for e in color if e["path"] == label)
                url = f"https://api.github.com/repos/{PV}/git/trees/{sha}"
                files = json.loads(fetch(url, root / f"{sha}.json"))["tree"]
                candidates = [dict(e, path=f"{folder}/{e['path']}") for e in files]
            paths = sorted(e["path"] for e in candidates if e["type"] == "blob"
                           and Path(e["path"]).parent.name == label_folder
                           and e["path"].lower().endswith((".jpg", ".jpeg", ".png"))
                           and (e["path"].startswith("raw/color/") if source == "pv"
                                else e["path"].startswith(("train/", "test/"))))
            inventory[f"{source}/{label}"] = len(paths)
            if not paths and label_folder:
                raise ValueError(f"No images found for {source}/{label}")
            if source == "pv":
                rng.shuffle(paths)
                paths = sorted(paths[:args.cap])
            jobs.extend((repo, source, label, path) for path in paths)
        if source == "pd":
            extras = sorted(e["path"] for e in tree if e["type"] == "blob"
                            and e["path"].lower().endswith((".jpg", ".jpeg", ".png"))
                            and Path(e["path"]).parent.name in {"Apple leaf", "grape leaf", "Soyabean leaf"})
            rng.shuffle(extras)
            jobs.extend((repo, source, "unknown", path) for path in extras[:120])
    print("Inventory:", inventory, flush=True)

    def inspect(job):
        repo, source, label, path = job
        safe_path = path
        if any(char in path for char in ':*?"<>|'):
            safe_path = f"renamed/{hashlib.sha256(path.encode()).hexdigest()}{Path(path).suffix}"
        local = f"images/{source}/{safe_path}"
        data = fetch(raw(repo, path), root / local)
        try:
            with Image.open(io.BytesIO(data)) as original:
                image = ImageOps.exif_transpose(original).convert("RGB")
                pixels = list(image.convert("L").resize((9, 8)).get_flattened_data())
                dhash = sum((pixels[y * 9 + x] > pixels[y * 9 + x + 1]) << (y * 8 + x)
                            for y in range(8) for x in range(8))
                digest = hashlib.sha256(data).hexdigest()
                decoded = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
                return dict(source=source, label=label, path=local,
                            sha256=digest, decoded=decoded, dhash=dhash,
                            width=image.width, height=image.height, filename=Path(path).name)
        except (OSError, ValueError):
            return None

    rows = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        for index, row in enumerate(pool.map(inspect, jobs), start=1):
            if row is not None:
                rows.append(row)
            if index % 200 == 0:
                print(f"Inspected {index}/{len(jobs)}", flush=True)

    # Union duplicate clusters and known same-leaf views before splitting.
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        parent[find(j)] = find(i)

    leaf_groups = {}
    for filename, groups in leafmap.items():
        for group in groups:
            label, _ = group.split(":::", maxsplit=1)
            leaf_groups[(label, filename.casefold())] = group
    keyed = {}
    near_pairs = 0
    known_leaf = 0
    for i, row in enumerate(rows):
        keys = [row["sha256"], row["decoded"]]
        group = leaf_groups.get((row["label"], Path(row["filename"]).stem.split("___")[-1].casefold()))
        if row["source"] == "pv" and group:
            keys.append(group)
            known_leaf += 1
        for key in keys:
            join(i, keyed.setdefault(key, i))
        for j, previous in enumerate(rows[:i]):
            if (row["dhash"] ^ previous["dhash"]).bit_count() <= 4:
                join(i, j)
                near_pairs += 1

    clusters = {}
    for i, row in enumerate(rows):
        clusters.setdefault(find(i), []).append(row)
    kept = []
    by_label = {label: [] for label in LABELS}
    overlap = conflicting = exact = external_repeats = 0
    for group, members in clusters.items():
        pv = [r for r in members if r["source"] == "pv"]
        pd = [r for r in members if r["source"] == "pd"]
        overlap += len(pd) if pv else 0
        candidates = pv or pd
        if len({r["label"] for r in candidates}) > 1:
            conflicting += len(candidates)
            continue
        unique = {r["decoded"]: r for r in candidates}
        exact += len(candidates) - len(unique)
        for row in unique.values():
            row["group"] = group
        if pv:
            by_label[pv[0]["label"]].append(list(unique.values()))
        else:
            first = next(iter(unique.values()))
            first["split"] = "unknown" if first["label"] == "unknown" else "external"
            kept.append(first)
            external_repeats += len(unique) - 1

    for label, groups in by_label.items():
        rng.shuffle(groups)
        if len(groups) < 10:
            raise ValueError(f"Too few independent groups for {label}: {len(groups)}")
        val = test = max(1, round(0.15 * len(groups)))
        for index, members in enumerate(groups):
            split = "test" if index < test else "val" if index < test + val else "train"
            for row in members:
                row["split"] = split
                kept.append(row)

    with (root / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(kept[0]))
        writer.writeheader()
        writer.writerows(kept)
    counts = {split: {label: sum(r["label"] == label and r["split"] == split for r in kept)
                      for label in LABELS} for split in ("train", "val", "test", "external")}
    audit = dict(revisions=REVISIONS, seed=SEED, cap=args.cap, inventory=inventory,
                 counts=counts, unknown_count=sum(r["split"] == "unknown" for r in kept), corrupt=len(jobs) - len(rows), leaf_metadata_matches=known_leaf,
                 near_duplicate_candidate_pairs=near_pairs, external_overlap_removed=overlap,
                 conflicting_cluster_images_removed=conflicting, exact_duplicates_removed=exact,
                 external_near_repeats_removed=external_repeats,
                 dimensions={s: {k: [min(r[k] for r in rows if r["source"] == s),
                                     max(r[k] for r in rows if r["source"] == s)]
                                 for k in ("width", "height")} for s in ("pv", "pd")})
    (root / "audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
