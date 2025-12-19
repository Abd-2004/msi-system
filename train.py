import argparse
import os
import pickle
import json
from pathlib import Path
from datetime import datetime
from collections import Counter

import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.decomposition import PCA

from config import CONFIG, training_classes, class_names
from utils import logger
from utils import copy_latest_run_to_msis
from data_utils import prepare_dataset_from_zip, load_dataset_robust, balance_augment
from features import extract_features

import matplotlib.pyplot as plt
import seaborn as sns


def main(args):
    # Prepare dataset path
    if args.dataset_zip:
        dataset_dir = prepare_dataset_from_zip(args.dataset_zip, extract_to=args.dataset_dir)
    elif args.dataset_dir:
        dataset_dir = args.dataset_dir
    else:
        raise ValueError("Provide --dataset_zip or --dataset_dir")

    images, labels = load_dataset_robust(dataset_dir)
    if len(images) == 0:
        raise ValueError("No valid images found! Check dataset structure.")

    logger.log(f"Loaded {len(images)} valid images")
    logger.log(f"Class distribution: {Counter(labels)}")

    augmented_images, augmented_labels = balance_augment(images, labels, target=CONFIG['target_samples_per_class'])

    logger.log(f"Augmented: {len(augmented_images)} images")

    X, y = extract_features(augmented_images, augmented_labels)
    logger.log(f"Feature vector shape: {X.shape}")

    # Splits
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=CONFIG['test_size'], random_state=CONFIG['random_state'], stratify=y)

    val_size_adjusted = CONFIG['val_size'] / (1 - CONFIG['test_size'])
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size_adjusted, random_state=CONFIG['random_state'], stratify=y_temp)

    logger.log(f"Training: {len(X_train)} samples")
    logger.log(f"Validation: {len(X_val)} samples")
    logger.log(f"Testing: {len(X_test)} samples")

    # Normalize
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # PCA determination
    pca_full = PCA(n_components=CONFIG['pca_variance'], random_state=CONFIG['random_state'])
    pca_full.fit(X_train_scaled)
    optimal_components = min(pca_full.n_components_, CONFIG['pca_max_components'])

    pca = PCA(n_components=optimal_components, random_state=CONFIG['random_state'])
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_val_pca = pca.transform(X_val_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    # SVM training with grid search (on scaled features)
    logger.log("Training SVM with hyperparameter search...")

    classes = np.unique(y_train)
    weights = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weight_dict = dict(zip(classes, weights))
    logger.log(f"Class weights: {class_weight_dict}")

    param_grid_svm = {'C': [1, 10, 50], 'gamma': ['scale', 'auto']}
    base_svm = SVC(kernel=CONFIG['svm_kernel'], probability=True, class_weight='balanced', random_state=CONFIG['random_state'])

    svm_grid = GridSearchCV(base_svm, param_grid_svm, cv=3, scoring='accuracy', n_jobs=CONFIG['n_jobs'], verbose=1)
    svm_grid.fit(X_train_scaled, y_train)
    svm_model = svm_grid.best_estimator_
    logger.log(f"Best SVM parameters: {svm_grid.best_params_}")

    y_val_pred_svm = svm_model.predict(X_val_scaled)
    y_val_proba_svm = svm_model.predict_proba(X_val_scaled)
    svm_val_acc = accuracy_score(y_val, y_val_pred_svm)

    print(classification_report(y_val, y_val_pred_svm, target_names=[training_classes[i] for i in range(6)], digits=4))

    # k-NN on PCA features
    logger.log("Training k-NN with grid search on PCA features...")
    param_grid_knn = {
        'n_neighbors': [3, 5, 7, 9, 11],
        'weights': ['uniform', 'distance'],
        'metric': ['euclidean', 'manhattan', 'cosine']
    }

    knn_grid = GridSearchCV(KNeighborsClassifier(), param_grid_knn, cv=3, scoring='accuracy', n_jobs=CONFIG['n_jobs'], verbose=1)
    knn_grid.fit(X_train_pca, y_train)
    knn_model = knn_grid.best_estimator_
    logger.log(f"Best k-NN params: {knn_grid.best_params_}")

    y_val_pred_knn = knn_model.predict(X_val_pca)
    knn_val_acc = accuracy_score(y_val, y_val_pred_knn)
    print(classification_report(y_val, y_val_pred_knn, target_names=[training_classes[i] for i in range(6)], digits=4))

    # Rejection helper
    def predict_with_rejection(model, X_scaled, threshold=CONFIG['confidence_threshold']):
        probas = model.predict_proba(X_scaled)
        max_probas = np.max(probas, axis=1)
        predictions = model.predict(X_scaled)
        uncertain_mask = max_probas < threshold
        predictions[uncertain_mask] = 6
        num_rejected = uncertain_mask.sum()
        rejection_rate = num_rejected / len(predictions) * 100
        return predictions, max_probas, rejection_rate

    y_val_pred_svm_rej, svm_conf, svm_rej_rate = predict_with_rejection(svm_model, X_val_scaled)
    y_val_pred_knn_rej, knn_conf, knn_rej_rate = predict_with_rejection(knn_model, X_val_pca)

    logger.log(f"SVM rejection rate: {svm_rej_rate:.2f}%")
    logger.log(f"k-NN rejection rate: {knn_rej_rate:.2f}%")

    # Test evaluation
    y_test_pred_svm, svm_test_conf, svm_test_rej = predict_with_rejection(svm_model, X_test_scaled)
    svm_mask = y_test_pred_svm < 6
    svm_test_acc = accuracy_score(y_test[svm_mask], y_test_pred_svm[svm_mask]) if svm_mask.any() else 0.0

    y_test_pred_knn, knn_test_conf, knn_test_rej = predict_with_rejection(knn_model, X_test_pca)
    knn_mask = y_test_pred_knn < 6
    knn_test_acc = accuracy_score(y_test[knn_mask], y_test_pred_knn[knn_mask]) if knn_mask.any() else 0.0

    logger.log(f"SVM Test Accuracy: {svm_test_acc:.4f} (rejected {svm_test_rej:.1f}%)")
    logger.log(f"k-NN Test Accuracy: {knn_test_acc:.4f} (rejected {knn_test_rej:.1f}%)")

    if svm_test_acc >= knn_test_acc:
        best_model = svm_model
        best_model_name = "SVM"
        best_acc = svm_test_acc
        best_params = svm_grid.best_params_
        use_pca = False
    else:
        best_model = knn_model
        best_model_name = "k-NN"
        best_acc = knn_test_acc
        best_params = knn_grid.best_params_
        use_pca = True

    logger.log(f"Best model: {best_model_name}")

    # Visuals
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (15, 10)

    fig = plt.figure(figsize=(18, 12))

    ax1 = plt.subplot(2, 3, 1)
    cm_svm = confusion_matrix(y_test[svm_mask], y_test_pred_svm[svm_mask]) if svm_mask.any() else np.zeros((6, 6), dtype=int)
    sns.heatmap(cm_svm, annot=True, fmt='d', cmap='Blues', ax=ax1,
                xticklabels=[training_classes[i] for i in range(6)],
                yticklabels=[training_classes[i] for i in range(6)])
    ax1.set_title(f'SVM Confusion Matrix\nAccuracy: {svm_test_acc:.4f}')

    ax2 = plt.subplot(2, 3, 2)
    cm_knn = confusion_matrix(y_test[knn_mask], y_test_pred_knn[knn_mask]) if knn_mask.any() else np.zeros((6, 6), dtype=int)
    sns.heatmap(cm_knn, annot=True, fmt='d', cmap='Greens', ax=ax2,
                xticklabels=[training_classes[i] for i in range(6)],
                yticklabels=[training_classes[i] for i in range(6)])
    ax2.set_title(f'k-NN Confusion Matrix\nAccuracy: {knn_test_acc:.4f}')

    ax3 = plt.subplot(2, 3, 3)
    ax3.hist(svm_test_conf, bins=50, alpha=0.6, label='SVM')
    ax3.hist(knn_test_conf, bins=50, alpha=0.6, label='k-NN')
    ax3.axvline(CONFIG['confidence_threshold'], linestyle='--', label=f'Rejection Threshold ({CONFIG["confidence_threshold"]})')
    ax3.set_xlabel('Confidence Score')
    ax3.set_ylabel('Frequency')
    ax3.set_title('Prediction Confidence Distribution')
    ax3.legend()

    ax4 = plt.subplot(2, 3, 4)
    class_dist = Counter(augmented_labels)
    classes = [training_classes[i] for i in range(6)]
    counts = [class_dist[i] for i in range(6)]
    bars = ax4.bar(classes, counts)
    ax4.set_ylabel('Number of Samples')
    ax4.set_title('Balanced Class Distribution (After Augmentation)')
    ax4.tick_params(axis='x', rotation=45)

    ax5 = plt.subplot(2, 3, 5)
    models = ['SVM', 'k-NN']
    val_accs = [svm_val_acc, knn_val_acc]
    test_accs = [svm_test_acc, knn_test_acc]
    x = np.arange(len(models))
    width = 0.35
    bars1 = ax5.bar(x - width/2, val_accs, width, label='Validation')
    bars2 = ax5.bar(x + width/2, test_accs, width, label='Test')
    ax5.set_ylabel('Accuracy')
    ax5.set_title('Model Performance Comparison')
    ax5.set_xticks(x)
    ax5.set_xticklabels(models)
    ax5.legend()
    ax5.set_ylim([0, 1])

    ax6 = plt.subplot(2, 3, 6)
    cm = cm_svm if best_model_name == 'SVM' else cm_knn
    per_class_acc = cm.diagonal() / (cm.sum(axis=1) + 1e-7)
    bars = ax6.bar([training_classes[i] for i in range(6)], per_class_acc)
    ax6.set_ylabel('Accuracy')
    ax6.set_title(f'Per-Class Accuracy ({best_model_name})')
    ax6.tick_params(axis='x', rotation=45)
    ax6.set_ylim([0, 1])

    plt.tight_layout()

    # Save run artifacts
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = Path(args.output_dir) / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save plots
    results_png = run_dir / 'results.png'
    plt.savefig(results_png, dpi=300, bbox_inches='tight')

    # Save models and transformers
    artifacts = {
        'svm_model': svm_model,
        'knn_model': knn_model,
        'scaler': scaler,
        'pca': pca,
        'best_model': best_model,
        'best_model_name': best_model_name,
        'use_pca': use_pca,
        'config': CONFIG,
        'class_names': class_names,
        'training_classes': training_classes
    }

    with open(run_dir / 'svm_model.pkl', 'wb') as f:
        pickle.dump(svm_model, f)
    with open(run_dir / 'knn_model.pkl', 'wb') as f:
        pickle.dump(knn_model, f)
    with open(run_dir / 'scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    with open(run_dir / 'pca_transformer.pkl', 'wb') as f:
        pickle.dump(pca, f)
    with open(run_dir / 'best_model_complete.pkl', 'wb') as f:
        pickle.dump(artifacts, f)

    metadata = {
        'timestamp': datetime.now().isoformat(),
        'dataset_size': {
            'original': len(images),
            'augmented': len(augmented_images),
            'train': len(X_train),
            'val': len(X_val),
            'test': len(X_test)
        },
        'augmentation_increase_pct': 0.0,
        'feature_dimensions': X.shape[1],
        'model_performance': {
            'svm': {
                'validation_accuracy': float(svm_val_acc),
                'test_accuracy': float(svm_test_acc),
                'rejection_rate': float(svm_test_rej),
                'best_params': svm_grid.best_params_
            },
            'knn': {
                'validation_accuracy': float(knn_val_acc),
                'test_accuracy': float(knn_test_acc),
                'rejection_rate': float(knn_test_rej),
                'best_params': knn_grid.best_params_
            }
        },
        'best_model': {
            'name': best_model_name,
            'accuracy': float(best_acc),
            'parameters': best_params
        },
        'config': CONFIG
    }

    with open(run_dir / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    logger.save(str(run_dir / 'log.txt'))

    print(f"Run saved to {run_dir}")
    
    copy_latest_run_to_msis(
        runs_dir=args.output_dir,
        msis_dir="msis"
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_zip', type=str, help='Path to dataset zip file')
    parser.add_argument('--dataset_dir', type=str, help='Path to extracted dataset dir')
    parser.add_argument('--output_dir', type=str, default='runs', help='Directory to save run artifacts')
    args = parser.parse_args()
    main(args)