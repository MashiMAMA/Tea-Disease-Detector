import os
import shutil
import random

# Paths (update these)
input_dir = r"D:\Research\New folder\Output_Cropped"   # Your source folder with class subfolders and images
output_dir = r"D:\Research\New folder\Labled"          # Where the renamed and split dataset will be saved

# Split ratios
train_ratio = 0.8
test_ratio = 0.1
val_ratio = 0.1

# Create output folder structure
for split in ["Train", "Test", "Validation"]:
    os.makedirs(os.path.join(output_dir, split), exist_ok=True)

# Get all class folders
classes = [d for d in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, d))]

# Find the smallest class size (for balancing)
min_count = min(len([f for f in os.listdir(os.path.join(input_dir, c)) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]) for c in classes)
print(f"⚖ Balancing dataset to {min_count} images per class...")

for cls in classes:
    class_path = os.path.join(input_dir, cls)
    images = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    # Shuffle images to randomize selection
    random.shuffle(images)

    # Balance the dataset by trimming to min_count
    images = images[:min_count]

    for idx, img_name in enumerate(images, start=1):
        new_name = f"{cls}_{idx:03d}.jpg"  # e.g. Healthy_001.jpg
        img_path = os.path.join(class_path, img_name)

        # Decide split folder
        if idx <= int(train_ratio * min_count):
            split = "Train"
        elif idx <= int((train_ratio + test_ratio) * min_count):
            split = "Test"
        else:
            split = "Validation"

        # Create class folder inside split
        split_class_path = os.path.join(output_dir, split, cls)
        os.makedirs(split_class_path, exist_ok=True)

        # Copy and rename the image
        shutil.copy(img_path, os.path.join(split_class_path, new_name))

print("✅ Dataset balanced, renamed, and split successfully!")
