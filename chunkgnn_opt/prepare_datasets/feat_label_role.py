import os
import json
import random
import numpy as np

num_nodes = {
    'Twitter': 41652230,
    'Friendster': 65608366,
}

def split_nodes(num_nodes, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=None):
    if seed is not None:
        random.seed(seed)
    
    nodes = list(range(num_nodes))
    random.shuffle(nodes)
    
    num_train = int(train_ratio * num_nodes)
    num_val = int(val_ratio * num_nodes)
    num_test = num_nodes - num_train - num_val
    
    train_nodes = nodes[:num_train]
    val_nodes = nodes[num_train:num_train + num_val]
    test_nodes = nodes[num_train + num_val:]
    
    return {
        "tr": train_nodes,
        "va": val_nodes,
        "te": test_nodes
    }

def save_to_json(data, filename):
    with open(filename, 'w') as f:
        json.dump(data, f, indent=4)

def generate_and_save_features(num_nodes, feature_dim=256, filename="feats.npy"):
    features = np.random.rand(num_nodes, feature_dim)
    np.save(filename, features)
    print(f"Features have been saved to {filename}")

def generate_and_save_class_map(num_nodes, num_classes=100, filename="class_map.json", seed=None):
    if seed is not None:
        random.seed(seed)
    
    class_map = {i: random.randint(0, num_classes - 1) for i in range(num_nodes)}
    save_to_json(class_map, filename)
    print(f"Class map has been saved to {filename}")

if __name__ == "__main__":
    num_nodes = num_nodes["Friendster"]  # Replace with your actual number of nodes
    root_folder = "/home/u2023010220/Codes/ChunkGNN/datasets/other-datasets/datasets/Friendster"  # Replace with your desired root folder

    if not os.path.exists(root_folder):
        os.makedirs(root_folder)

    role_filename = os.path.join(root_folder, "role.json")
    feats_filename = os.path.join(root_folder, "feats.npy")
    class_map_filename = os.path.join(root_folder, "class_map.json")

    result = split_nodes(num_nodes, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42)
    save_to_json(result, role_filename)
    print(f"Node roles have been saved to {role_filename}")
    
    generate_and_save_features(num_nodes, feature_dim=200, filename=feats_filename)
    generate_and_save_class_map(num_nodes, num_classes=100, filename=class_map_filename, seed=42)

