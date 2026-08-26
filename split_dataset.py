import os, glob, random, shutil

IMAGES_SRC = 'data/raw'                       # your original downloaded images (Day 2, Step 1)
DATASET_ROOT = 'data/dataset'                 # searched recursively — the export's folder name doesn't matter
DEST = 'data/dataset'
random.seed(42)

exclude = (os.path.join(DEST, 'images') + os.sep, os.path.join(DEST, 'labels') + os.sep)

label_files = [
    f for f in glob.glob(os.path.join(DATASET_ROOT, '**', '*.txt'), recursive=True)
    if os.path.basename(f) not in ('obj.names', 'train.txt', 'obj.data')
    and not f.startswith(exclude)
]
random.shuffle(label_files)

split_idx = int(len(label_files) * 0.8)
splits = {'train': label_files[:split_idx], 'val': label_files[split_idx:]}

for split, files in splits.items():
    os.makedirs(f'{DEST}/images/{split}', exist_ok=True)
    os.makedirs(f'{DEST}/labels/{split}', exist_ok=True)
    for label_path in files:
        name = os.path.splitext(os.path.basename(label_path))[0]
        img_matches = glob.glob(os.path.join(IMAGES_SRC, name + '.*'))
        if not img_matches:
            continue  # no matching image found — skip
        shutil.copy(img_matches[0], f'{DEST}/images/{split}/')
        shutil.copy(label_path, f'{DEST}/labels/{split}/')

print({k: len(v) for k, v in splits.items()})