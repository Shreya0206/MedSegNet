import os
import hashlib
from collections import defaultdict

def get_file_hash(file_path):
    hash_md5 = hashlib.md5()
    try:
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    except:
        return None

def find_duplicates(root_dir):
    print(f"Scanning {root_dir} for duplicates (optimized by size)...")
    size_map = defaultdict(list)
    total_files = 0
    valid_extensions = ('.png', '.jpg', '.jpeg', '.tif', '.bmp', '.gif')

    # Step 1: Walk the directory and group by file sizes (Fast)
    for root, _, files in os.walk(root_dir):
        for file in files:
            if file.lower().endswith(valid_extensions):
                try:
                    path = os.path.join(root, file)
                    size_map[os.path.getsize(path)].append(path)
                    total_files += 1
                except: continue

    print(f"Total images found: {total_files}")
    
    # Step 2: Compare hashes (Summarized)
    duplicates_count = 0
    duplicate_sets = 0
    sample_duplicates = []

    for size, paths in size_map.items():
        if len(paths) > 1:
            hashes = defaultdict(list)
            for path in paths:
                h = get_file_hash(path)
                if h:
                    hashes[h].append(path)
            
            for h, h_paths in hashes.items():
                if len(h_paths) > 1:
                    duplicate_sets += 1
                    duplicates_count += (len(h_paths) - 1)
                    if len(sample_duplicates) < 10:
                        sample_duplicates.append((h_paths[0], h_paths[1:]))

    print("\n--- RESULTS ---")
    print(f"Total Unique Images:  {total_files - duplicates_count:,}")
    print(f"Total Duplicates:     {duplicates_count:,}")
    print(f"Duplicate Image Sets: {duplicate_sets:,}")
    
    if sample_duplicates:
        print("\n--- SAMPLE DUPLICATES ---")
        for orig, dups in sample_duplicates:
            print(f"File: {os.path.basename(orig)}")
            print(f"  Repeats: {len(dups)}")
    
    print(f"\nScan completed successfully!")

if __name__ == "__main__":
    find_duplicates("../datasets")
