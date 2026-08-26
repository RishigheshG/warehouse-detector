import requests, os, random

os.makedirs('data/raw', exist_ok=True)
random.seed(42)

candidates = random.sample(range(1, 536435), 500)  # oversample, then filter
kept = 0

for i in candidates:
    idx = f"{i:05d}"
    meta_url = f"https://aft-vbi-pds.s3.amazonaws.com/metadata/{idx}.json"
    img_url = f"https://aft-vbi-pds.s3.amazonaws.com/bin-images/{idx}.jpg"

    try:
        meta = requests.get(meta_url, timeout=10).json()
        n_items = len(meta.get('BIN_FCSKU_DATA', {}))
    except Exception:
        continue

    if 3 <= n_items <= 10:  # skip near-empty or overwhelming bins
        img = requests.get(img_url, timeout=10)
        with open(f"data/raw/{idx}.jpg", "wb") as f:
            f.write(img.content)
        kept += 1

    if kept >= 250:
        break

print(f"Downloaded {kept} images")