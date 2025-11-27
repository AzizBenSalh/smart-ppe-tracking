#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Unifie deux datasets YOLO vers un schéma commun et crée automatiquement
le dossier de sortie ./Unified_EPI_output (train/val/test + data.yaml).

Layouts gérés:
- YOLO standard: images/{train,val,test} + labels/{train,val,test}
- Splits à la racine: train|valid|val|test avec images/labels ou fichiers côte à côte
- Layout "plat": image(s)/ + labels(/labels)?

Dépendances: pyyaml, tqdm
> pip install pyyaml tqdm
"""

import argparse, shutil, yaml
from pathlib import Path
from tqdm import tqdm

UNIFIED_CLASSES = ["helmet", "vest", "head", "person"]

MAP_NAMES_DATASET1 = {
    "helmet": "helmet",
    "vest": "vest",
    "head": "head",
    "person": "person",
}
MAP_NAMES_DATASET2 = {
    "Safety-Helmet": "helmet",
    "Reflective-Jacket": "vest",
}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
LBL_EXT = ".txt"

# ---------------- utils ----------------
def load_yaml(path_yaml: Path):
    with open(path_yaml, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def read_class_names_from_yaml(path_yaml: Path):
    if not path_yaml.exists():
        return []
    y = load_yaml(path_yaml)
    names = y.get("names", [])
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names.keys(), key=lambda k: int(k))]
    return names

def build_index_to_unified_idx_map(src_names, name_map):
    idx_map = {}
    for i, n in enumerate(src_names):
        if n in name_map:
            unified_name = name_map[n]
            if unified_name in UNIFIED_CLASSES:
                idx_map[i] = UNIFIED_CLASSES.index(unified_name)
    return idx_map

def rewrite_label_file(src_label_path: Path, dst_label_path: Path, idx_map: dict):
    if not src_label_path or not src_label_path.exists():
        return 0, 0
    dst_label_path.parent.mkdir(parents=True, exist_ok=True)
    kept, total = 0, 0
    with open(src_label_path, "r", encoding="utf-8") as fin, \
         open(dst_label_path, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            total += 1
            parts = line.split()
            try:
                old_idx = int(parts[0])
            except ValueError:
                continue
            if old_idx in idx_map:
                parts[0] = str(idx_map[old_idx])
                fout.write(" ".join(parts) + "\n")
                kept += 1
    return kept, total

def _first_existing(*cands: Path):
    for p in cands:
        if p and p.exists():
            return p
    return None

def iter_images(dir_path: Path):
    return [p for p in dir_path.rglob("*") if p.suffix.lower() in IMG_EXTS]

# ------------- copies selon layout -------------
def copy_yolo_standard(src_root: Path, dst_root: Path, idx_map: dict, prefix: str):
    for split in ["train", "val", "test"]:
        src_img = src_root / "images" / split
        src_lbl = src_root / "labels" / split
        if not src_img.exists():
            continue
        dst_img = dst_root / "images" / split
        dst_lab = dst_root / "labels" / split
        dst_img.mkdir(parents=True, exist_ok=True)
        dst_lab.mkdir(parents=True, exist_ok=True)
        for img in tqdm(iter_images(src_img), desc=f"{prefix}:{split} (yolo std)"):
            out_img = dst_img / f"{prefix}__{img.name}"
            out_lab = dst_lab / f"{prefix}__{img.stem}{LBL_EXT}"
            shutil.copy2(img, out_img)
            rewrite_label_file(src_lbl / f"{img.stem}{LBL_EXT}", out_lab, idx_map)

def copy_split_root(src_root: Path, dst_root: Path, idx_map: dict, prefix: str):
    for split in ["train", "valid", "val", "test"]:
        sdir = src_root / split
        if not sdir.exists():
            continue
        img_dir = _first_existing(sdir / "images", sdir / "image", sdir)
        lbl_dir = _first_existing(sdir / "labels", sdir / "label", sdir / "labels" / "labels")

        same_folder = (img_dir == sdir) and (lbl_dir in [sdir, None])
        out_split = "val" if split == "valid" else split
        dst_img = dst_root / "images" / out_split
        dst_lab = dst_root / "labels" / out_split
        dst_img.mkdir(parents=True, exist_ok=True)
        dst_lab.mkdir(parents=True, exist_ok=True)

        if same_folder:
            imgs = [p for p in sdir.iterdir() if p.suffix.lower() in IMG_EXTS]
            for img in tqdm(imgs, desc=f"{prefix}:{split} (flat-in-split)"):
                out_img = dst_img / f"{prefix}__{img.name}"
                out_lab = dst_lab / f"{prefix}__{img.stem}{LBL_EXT}"
                shutil.copy2(img, out_img)
                rewrite_label_file(sdir / f"{img.stem}{LBL_EXT}", out_lab, idx_map)
        else:
            if not img_dir:
                continue
            for img in tqdm(iter_images(img_dir), desc=f"{prefix}:{split} (images/labels)"):
                out_img = dst_img / f"{prefix}__{img.name}"
                out_lab = dst_lab / f"{prefix}__{img.stem}{LBL_EXT}"
                shutil.copy2(img, out_img)
                src_lab = None
                if lbl_dir and (lbl_dir / f"{img.stem}{LBL_EXT}").exists():
                    src_lab = lbl_dir / f"{img.stem}{LBL_EXT}"
                else:
                    alt = img.with_suffix(LBL_EXT)
                    if alt.exists():
                        src_lab = alt
                rewrite_label_file(src_lab, out_lab, idx_map)

def copy_flat(src_root: Path, dst_root: Path, idx_map: dict, prefix: str):
    img_dir = _first_existing(src_root / "images", src_root / "image")
    lbl_dir = _first_existing(src_root / "labels", src_root / "label", src_root / "labels" / "labels")
    if not img_dir:
        return
    dst_img = dst_root / "images" / "train"
    dst_lab = dst_root / "labels" / "train"
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lab.mkdir(parents=True, exist_ok=True)
    for img in tqdm(iter_images(img_dir), desc=f"{prefix}:flat"):
        out_img = dst_img / f"{prefix}__{img.name}"
        out_lab = dst_lab / f"{prefix}__{img.stem}{LBL_EXT}"
        shutil.copy2(img, out_img)
        src_lab = None
        if lbl_dir and (lbl_dir / f"{img.stem}{LBL_EXT}").exists():
            src_lab = lbl_dir / f"{img.stem}{LBL_EXT}"
        else:
            alt = img.with_suffix(LBL_EXT)
            if alt.exists():
                src_lab = alt
        rewrite_label_file(src_lab, out_lab, idx_map)

def detect_and_copy(src_root: Path, dst_root: Path, idx_map: dict):
    prefix = src_root.name.replace(" ", "_")
    # 1) YOLO standard
    if (src_root / "images").exists() and (src_root / "labels").exists():
        if any((src_root / "images" / s).exists() for s in ["train","val","test"]):
            return copy_yolo_standard(src_root, dst_root, idx_map, prefix)
    # 2) splits à la racine
    if any((src_root / s).exists() for s in ["train", "valid", "val", "test"]):
        return copy_split_root(src_root, dst_root, idx_map, prefix)
    # 3) layout plat
    return copy_flat(src_root, dst_root, idx_map, prefix)

def write_unified_yaml(dst_root: Path, project_name: str = "unified_epi"):
    data = {
        "path": str(dst_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: n for i, n in enumerate(UNIFIED_CLASSES)},
        "nc": len(UNIFIED_CLASSES),
    }
    with open(dst_root / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)

# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser(description="Unifie deux datasets YOLO (sortie auto ./Unified_EPI_output).")
    ap.add_argument("--ds1", type=Path, required=True, help="Racine du Dataset 1 (ex: ./archive)")
    ap.add_argument("--ds2", type=Path, required=True, help="Racine du Dataset 2 (ex: ./safety-Helmet-Reflective-Jacket)")
    ap.add_argument("--name", type=str, default="unified_epi", help="Nom du dataset unifié")
    ap.add_argument("--clean", action="store_true",
                    help="(optionnel) vide le dossier de sortie avant copie")
    args = ap.parse_args()

    # sortie AUTO dans ./Unified_EPI_output
    out_root = Path.cwd() / "Unified_EPI_output"
    (out_root / "images").mkdir(parents=True, exist_ok=True)
    (out_root / "labels").mkdir(parents=True, exist_ok=True)
    if args.clean:
        # attention: supprime contenu mais conserve la structure
        for sub in ["images/train","images/val","images/test","labels/train","labels/val","labels/test"]:
            p = out_root / sub
            if p.exists():
                for f in p.rglob("*"):
                    if f.is_file():
                        f.unlink()

    # lire classes
    names1 = read_class_names_from_yaml(args.ds1 / "data.yaml")
    names2 = read_class_names_from_yaml(args.ds2 / "data.yaml")

    idx_map1 = build_index_to_unified_idx_map(names1, MAP_NAMES_DATASET1) if names1 else {}
    idx_map2 = build_index_to_unified_idx_map(names2, MAP_NAMES_DATASET2) if names2 else {}

    # copier
    detect_and_copy(args.ds1, out_root, idx_map1)
    detect_and_copy(args.ds2, out_root, idx_map2)

    # écrire data.yaml
    write_unified_yaml(out_root, args.name)

    print("✅ Unification terminée.")
    print(f"Dossier unifié : {out_root.resolve()}")
    print(f"Classes unifiées : {UNIFIED_CLASSES}")

if __name__ == "__main__":
    main()
