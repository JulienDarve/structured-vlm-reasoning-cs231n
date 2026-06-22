"""Uploaders for the /data Volume.

Two complementary entrypoints:

1. **DOCCI images** — pull straight from Google's public bucket inside Modal
   (cloud-to-cloud, no local bandwidth needed):
       modal run modal/upload_data.py::download_docci

2. **LGT pickle + JSONL + bbox metadata** — upload your local copy (these are
   smaller and not on a public mirror):
       tar -czf lgt_bundle.tar.gz modal_data/
       modal run modal/upload_data.py --local-tar-path ./lgt_bundle.tar.gz

Expected local mirror layout for the tarball uploader:
    ./modal_data/
      exp6/augmented_train_5000_qwen.pkl
      LongPerceptualThought/LongGroundedThoughts_full.jsonl
      LongPerceptualThought/lgt_bbox_complete.json

Single-file updates: `modal volume put cs231n-data <local> <remote>`.
V* Bench is downloaded on first eval (see evals.py) — no need to upload it.
"""
from __future__ import annotations

import os

import modal

from lib.app import VOLUMES, app, image, volume

# DOCCI is ~14 GB of images + small metadata; pulling from this public GCS
# bucket runs cloud-to-cloud, so it should finish in a few minutes.
DOCCI_BUCKET = "https://storage.googleapis.com/docci/data"
DOCCI_FILES = [
    "docci_images.tar.gz",          # ~13 GB — the train/test/qual images
    "docci_metadata.jsonlines",     # small, captions + bbox metadata
    "docci_descriptions.jsonlines", # small, alt descriptions
]
DOCCI_DEST = "/data/LongPerceptualThought/docci"


@app.function(image=image, volumes=VOLUMES, timeout=2 * 60 * 60)
def download_docci(force: bool = False, files: list[str] | None = None) -> dict:
    """Pull the official DOCCI release from Google's public bucket into /data.

    Skips files that already exist on the Volume unless `force=True`. The image
    tarball is streamed straight to disk (never held in memory) and extracted
    into /data/LongPerceptualThought/docci/images/. Idempotent.
    """
    import tarfile
    import urllib.request

    os.makedirs(DOCCI_DEST, exist_ok=True)
    images_dir = os.path.join(DOCCI_DEST, "images")
    targets = files or DOCCI_FILES
    report: dict = {"downloaded": [], "skipped": [], "extracted": 0}

    for fname in targets:
        url = f"{DOCCI_BUCKET}/{fname}"
        local_path = os.path.join(DOCCI_DEST, fname)

        if os.path.exists(local_path) and not force:
            print(f"  already present, skipping download: {fname}")
            report["skipped"].append(fname)
        else:
            print(f"  downloading {url} -> {local_path}")
            tmp_path = local_path + ".part"
            with urllib.request.urlopen(url) as resp, open(tmp_path, "wb") as out:
                total = int(resp.headers.get("Content-Length", 0))
                read = 0
                chunk = 1024 * 1024  # 1 MiB
                while True:
                    buf = resp.read(chunk)
                    if not buf:
                        break
                    out.write(buf)
                    read += len(buf)
                    if total and read % (256 * chunk) < chunk:
                        print(f"    {read/1e9:.2f} / {total/1e9:.2f} GB")
            os.replace(tmp_path, local_path)
            print(f"    done ({os.path.getsize(local_path)/1e9:.2f} GB)")
            report["downloaded"].append(fname)

        if fname.endswith(".tar.gz"):
            # Extract iff images dir is missing or force=True so we don't
            # re-explode 14 GB on every re-run.
            if force or not os.path.isdir(images_dir) or not os.listdir(images_dir):
                print(f"  extracting {fname} ...")
                with tarfile.open(local_path, "r:gz") as tf:
                    tf.extractall(DOCCI_DEST)
                n_imgs = sum(
                    1 for _ in os.scandir(images_dir)
                    if _.is_file()
                ) if os.path.isdir(images_dir) else 0
                print(f"    extracted ~{n_imgs} files into {images_dir}")
                report["extracted"] += n_imgs
            else:
                print(f"  images dir already populated, skipping extract.")

    volume.commit()
    print(f"\nDone. /data/LongPerceptualThought contents: "
          f"{sorted(os.listdir('/data/LongPerceptualThought'))}")
    return report


@app.function(image=image, volumes=VOLUMES, timeout=60 * 60)
def upload(tar_bytes: bytes, strip_prefix: str = "modal_data/") -> dict:
    """Receive a tar.gz blob and extract it into /data, dropping `strip_prefix`.

    Called via the local entrypoint below — clients should not invoke directly.
    """
    import io
    import tarfile

    bio = io.BytesIO(tar_bytes)
    extracted = 0
    skipped = 0
    with tarfile.open(fileobj=bio, mode="r:gz") as tf:
        for member in tf.getmembers():
            name = member.name
            if strip_prefix and name.startswith(strip_prefix):
                name = name[len(strip_prefix):]
            if not name or name == ".":
                skipped += 1
                continue
            member.name = name
            tf.extract(member, path="/data")
            extracted += 1

    volume.commit()
    print(f"Extracted {extracted} members into /data (skipped {skipped}).")
    listing = sorted(os.listdir("/data"))
    print(f"/data contents: {listing}")
    return {"extracted": extracted, "skipped": skipped, "top_level": listing}


@app.local_entrypoint()
def main(local_tar_path: str, strip_prefix: str = "modal_data/"):
    """Stream a local tar.gz file up to the Volume (LGT pickle + JSONL bundle)."""
    path = os.path.abspath(local_tar_path)
    size_gb = os.path.getsize(path) / 1e9
    print(f"Uploading {path} ({size_gb:.2f} GB) to /data on volume cs231n-data ...")
    with open(path, "rb") as f:
        data = f.read()
    result = upload.remote(data, strip_prefix=strip_prefix)
    print(f"\nDone. {result}")


@app.local_entrypoint()
def docci(force: bool = False):
    """Pull DOCCI directly from Google's bucket into the Volume.

        modal run modal/upload_data.py::docci
        modal run modal/upload_data.py::docci --force          # re-download
    """
    result = download_docci.remote(force=force)
    print(f"\nDOCCI download summary: {result}")
