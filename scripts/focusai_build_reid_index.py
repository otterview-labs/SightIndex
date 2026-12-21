"""Build the FocusAI native-box ReID index for the existing 5090 pilot gallery."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import torch

from app.services.t04_retrieval import (
    NATIVE_REID_INDEX_VERSION,
    T04Models,
    index_path,
    load_pixels,
    media_path,
    native_person_crop,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "database", "data"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with np.load(index_path(args.root, "reid", "person_crop"), allow_pickle=False) as old:
        ids = old["ids"].tolist()
    model = T04Models(args.root)
    vectors = []
    with sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        for key in ids:
            bbox, url = db.execute(
                "select c.bbox,i.image_url from person_crops c "
                "join images i on i.id=c.image_id where c.id=?",
                (key,),
            ).fetchone()
            path = media_path(args.data, url)
            if path is None:
                raise FileNotFoundError(f"Missing original media for {key}")
            body = native_person_crop(load_pixels(path), json.loads(bbox))
            vectors.append(model.embed("reid", body))
    destination = index_path(args.root, "reid-native", "person_crop")
    working = destination.with_suffix(".partial")
    with working.open("wb") as out:
        np.savez(
            out, ids=np.asarray(ids), vectors=np.stack(vectors), version=NATIVE_REID_INDEX_VERSION
        )
    working.replace(destination)
    print(f"{len(ids)} rows indexed at {destination}")


if __name__ == "__main__":
    main()
