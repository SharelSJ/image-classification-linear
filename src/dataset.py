# Data pipeline from raw architectural images to numerical observations
# X,y (prepares features and labels)

# Import libraries
from pathlib import Path          # Navigate files and directories
from PIL import Image             # Decode and process images
import numpy as np                # Numerical operations

# X(N,D), y(N,), image_paths_all
def load_dataset(data_dir, image_size=64, color_mode="RGB"):

    # Define class-to-label mapping
    class_to_label = {
        "interior": 0,
        "exterior": 1,
        "aerial": 2
    }

    # From data_dir dataset, load image file paths to image_paths_all
    image_paths_all = sorted([
        path for path in Path(data_dir).rglob("*")
        if path.is_file()
        and path.suffix.lower() in {
            ".webp",
            ".png",
            ".jpg"
        }
    ])
    
    X_list = []
    y_list = []
    
    # Associate each image path with label
    for path in image_paths_all:
        class_name = path.parent.name
        label = class_to_label[class_name]
        
        vec = preprocess_image(
            path,
            image_size=image_size,
            color_mode=color_mode)
        
        X_list.append(vec)
        y_list.append(label)

    X = np.array(X_list)
    y = np.array(y_list)
    
    return X, y, image_paths_all

# PIL Image object -> (D,)
def preprocess_image(image_path, image_size=64, color_mode="RGB"):

    
    # Context manager to close image file after reading
    with Image.open(image_path) as image:
        image = image.convert(color_mode)
        image = image.resize((image_size, image_size))

        image_array = np.array(image).astype(np.float32) / 255.0
        image_vector = image_array.flatten()

    return image_vector

# y labels -> observation indices
def stratified_split(y, holdout_fraction=0.2, seed=88):
    # Initialize split containers
    train_indices = []
    val_indices = []
    test_indices = []
    
    # Create seeded random number generator
    rng = np.random.default_rng(seed)
    
    # For each category: 0 1 2
    for cls in np.unique(y):
        # retrieve indices for clas
        class_indices = np.where (y == cls)[0]
        
        # shuffle indices within class
        class_indices = rng.permutation(class_indices)
        
        # calc number of observations
        n = len(class_indices)
        
        # calc train/val/test counts
        n_val = round(n * holdout_fraction)
        n_test = round(n * holdout_fraction)
        n_train = n - n_val - n_test
        
        # slice indices
        train_indices.extend(class_indices[:n_train]) # [:8]
        val_indices.extend(class_indices[n_train:n_train+n_val]) # [8:11]
        test_indices.extend(class_indices[n_train+n_val:]) # [11:]
        
    return train_indices, val_indices, test_indices

def group_split(y, groups, seed=88, n_trials=5000):

    y = np.asarray(y)
    groups = np.asarray(groups)

    assert len(y) == len(groups)

    rng = np.random.default_rng(seed)

    unique_groups = np.unique(groups)
    classes = np.unique(y)

    n_groups = len(unique_groups)

    if n_groups < 3:
        raise ValueError("At least three independent groups are required.")

    # Target proportions
    target = np.array([0.6, 0.2, 0.2])

    best_score = np.inf
    best_split = None

    for _ in range(n_trials):

        # 1. Shuffle groups
        shuffled = rng.permutation(unique_groups)

        # 2. Allocate entire groups
        n_val = max(1, round(n_groups * 0.2))
        n_test = max(1, round(n_groups * 0.2))
        n_train = n_groups - n_val - n_test

        train_groups = shuffled[:n_train]
        val_groups = shuffled[n_train:n_train + n_val]
        test_groups = shuffled[n_train + n_val:]

        # 3. Retrieve observation indices
        train_indices = np.where(np.isin(groups, train_groups))[0]
        val_indices = np.where(np.isin(groups, val_groups))[0]
        test_indices = np.where(np.isin(groups, test_groups))[0]

        splits = [train_indices, val_indices, test_indices]

        # 4. Require every class in every split
        if any(len(np.unique(y[idx])) != len(classes)
               for idx in splits):
            continue

        # 5. Measure deviation from target split sizes
        proportions = np.array([
            len(idx) / len(y) for idx in splits
        ])

        size_error = np.sum((proportions - target) ** 2)

        # 6. Measure deviation from target class allocation
        class_error = 0

        for cls in classes:

            total_cls = np.sum(y == cls)

            class_proportions = np.array([
                np.sum(y[idx] == cls) / total_cls
                for idx in splits
            ])

            class_error += np.sum(
                (class_proportions - target) ** 2
            )

        score = size_error + class_error / len(classes)

        # 7. Retain best partition
        if score < best_score:
            best_score = score
            best_split = splits

    if best_split is None:
        raise ValueError(
            "No valid group split found containing all classes."
        )

    train_indices, val_indices, test_indices = best_split

    # 8. Verify no group overlap
    assert not set(groups[train_indices]) & set(groups[val_indices])
    assert not set(groups[train_indices]) & set(groups[test_indices])
    assert not set(groups[val_indices]) & set(groups[test_indices])

    # 9. Verify complete dataset coverage
    combined = np.concatenate(best_split)

    assert len(combined) == len(y)
    assert len(np.unique(combined)) == len(y)

    return train_indices, val_indices, test_indices