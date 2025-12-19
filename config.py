CONFIG = {
    # Data Augmentation
    'augmentation_ratio': 0.35,  # 35% augmentation (exceeds 30% requirement)
    'target_samples_per_class': 500,  # Balance classes to this size
    
    # Feature Extraction
    'image_size': (128, 128),
    'color_hist_bins': 16,
    'hog_orientations': 9,
    'hog_pixels_per_cell': (8, 8),
    'hog_cells_per_block': (2, 2),
    'lbp_points': 24,
    'lbp_radius': 3,
    
    # pca for knn
    'pca_variance': 0.95,
    'pca_max_components': 200,

    # Model Parameters
    'svm_kernel': 'rbf',
    'svm_C': 10,
    'svm_gamma': 'scale',
    'knn_neighbors': 5,
    'knn_weights': 'distance',
    'knn_metric': 'euclidean',
    
    # Rejection Mechanism
    'confidence_threshold': 0.60,
    
    # Data Split
    'test_size': 0.15,
    'val_size': 0.15,
    'random_state': 42,
    
    # Performance
    'n_jobs': 4,  # Parallel processing
    'batch_size': 100,
}

class_names = {
    0: 'Glass', 1: 'Paper', 2: 'Cardboard',
    3: 'Plastic', 4: 'Metal', 5: 'Trash',
    6: 'Unknown'
}

training_classes = {k: v for k, v in class_names.items() if k < 6}