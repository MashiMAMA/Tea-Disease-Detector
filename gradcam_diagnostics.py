import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
import cv2
import os

# === Configuration ===
MODEL_PATH = "tea_leaf_model5.h5"
TEST_DIR = r"D:\Research\4 Preprocessed\Leaf_Disease_Dataset5\Test"
IMG_SIZE = (256, 256)
LAST_CONV_LAYER_NAME = "conv2d_2"

# === Load Model ===
model = keras.models.load_model(MODEL_PATH)
dummy_input = tf.zeros((1, 256, 256, 3))
_ = model(dummy_input)

class_names = sorted(os.listdir(TEST_DIR))
print(f"Classes: {class_names}\n")


def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    """Generate Grad-CAM heatmap."""
    last_conv_layer_idx = None
    for idx, layer in enumerate(model.layers):
        if layer.name == last_conv_layer_name:
            last_conv_layer_idx = idx
            break
    
    conv_model = keras.Model(
        inputs=model.layers[0].input,
        outputs=model.layers[last_conv_layer_idx].output
    )
    
    classifier_input = keras.Input(shape=model.layers[last_conv_layer_idx].output.shape[1:])
    x = classifier_input
    for layer in model.layers[last_conv_layer_idx + 1:]:
        x = layer(x)
    classifier_model = keras.Model(inputs=classifier_input, outputs=x)
    
    with tf.GradientTape() as tape:
        conv_output = conv_model(img_array)
        tape.watch(conv_output)
        preds = classifier_model(conv_output)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]
    
    grads = tape.gradient(class_channel, conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_output = conv_output[0]
    heatmap = conv_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
    return heatmap.numpy()


def analyze_heatmap_quality(heatmap):
    """
    Analyze heatmap for common issues.
    Returns dict with diagnostic metrics.
    """
    h, w = heatmap.shape
    
    # Issue 1: Border attention (edges of image)
    border_thickness = 10
    border_mask = np.zeros_like(heatmap, dtype=bool)
    border_mask[:border_thickness, :] = True
    border_mask[-border_thickness:, :] = True
    border_mask[:, :border_thickness] = True
    border_mask[:, -border_thickness:] = True
    
    border_attention = np.mean(heatmap[border_mask])
    center_attention = np.mean(heatmap[~border_mask])
    border_ratio = border_attention / (center_attention + 1e-10)
    
    # Issue 2: Diffuseness (uncertainty)
    # Low standard deviation = diffuse/uncertain
    attention_std = np.std(heatmap)
    attention_entropy = -np.sum(heatmap * np.log(heatmap + 1e-10))
    
    # Issue 3: Peak concentration (where is attention focused?)
    top_20_percent = np.percentile(heatmap, 80)
    focused_pixels = np.sum(heatmap > top_20_percent) / heatmap.size
    
    return {
        'border_ratio': border_ratio,
        'attention_std': attention_std,
        'attention_entropy': attention_entropy,
        'focused_ratio': focused_pixels,
        'max_attention': np.max(heatmap),
        'mean_attention': np.mean(heatmap)
    }


def diagnose_single_image(img_path, model, class_names):
    """Comprehensive diagnosis of a single image."""
    # Load and preprocess
    img = keras.preprocessing.image.load_img(img_path, target_size=IMG_SIZE)
    img_array = keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    
    # Prediction
    preds = model.predict(img_array, verbose=0)
    pred_class = np.argmax(preds[0])
    confidence = preds[0][pred_class]
    
    # Generate heatmap
    heatmap = make_gradcam_heatmap(img_array, model, LAST_CONV_LAYER_NAME)
    
    # Analyze quality
    metrics = analyze_heatmap_quality(heatmap)
    
    # Visualize with diagnostics
    fig = plt.figure(figsize=(16, 5))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.2])
    
    # Original
    ax1 = fig.add_subplot(gs[0])
    ax1.imshow(img)
    ax1.set_title("Original Image", fontweight='bold')
    ax1.axis('off')
    
    # Heatmap
    ax2 = fig.add_subplot(gs[1])
    im = ax2.imshow(heatmap, cmap='jet')
    ax2.set_title("Grad-CAM Heatmap", fontweight='bold')
    ax2.axis('off')
    plt.colorbar(im, ax=ax2, fraction=0.046)
    
    # Overlay
    ax3 = fig.add_subplot(gs[2])
    heatmap_resized = cv2.resize(heatmap, (img.size[0], img.size[1]))
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    overlay = heatmap_colored * 0.4 + np.array(img)
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    ax3.imshow(overlay)
    ax3.set_title(f"Prediction: {class_names[pred_class]}\nConf: {confidence:.2%}", 
                  fontweight='bold')
    ax3.axis('off')
    
    # Diagnostics
    ax4 = fig.add_subplot(gs[3])
    ax4.axis('off')
    
    # Determine issues
    issues = []
    if metrics['border_ratio'] > 1.2:
        issues.append("⚠ BORDER FOCUS")
    if metrics['attention_std'] < 0.15:
        issues.append("⚠ DIFFUSE/UNCERTAIN")
    if metrics['focused_ratio'] < 0.05:
        issues.append("⚠ NO CLEAR FOCUS")
    
    status = "✓ GOOD" if len(issues) == 0 else "✗ ISSUES FOUND"
    status_color = 'green' if len(issues) == 0 else 'red'
    
    diagnostic_text = f"""
DIAGNOSTIC REPORT
{'='*30}

Status: {status}

Prediction: {class_names[pred_class]}
Confidence: {confidence:.2%}

METRICS:
{'─'*30}
Border Ratio: {metrics['border_ratio']:.3f}
  {'✓ Good' if metrics['border_ratio'] <= 1.2 else '✗ Border focus detected'}

Attention Std: {metrics['attention_std']:.3f}
  {'✓ Good' if metrics['attention_std'] >= 0.15 else '✗ Too diffuse'}

Focus Ratio: {metrics['focused_ratio']:.3f}
  {'✓ Good' if metrics['focused_ratio'] >= 0.05 else '✗ Weak focus'}

ISSUES DETECTED:
{'─'*30}
"""
    
    if issues:
        for issue in issues:
            diagnostic_text += f"{issue}\n"
    else:
        diagnostic_text += "None - Model focusing correctly\n"
    
    ax4.text(0.05, 0.95, diagnostic_text, transform=ax4.transAxes,
             fontsize=9, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.show()
    
    return metrics, issues


def batch_diagnosis(test_dir, model, class_names, samples_per_class=3):
    """Diagnose multiple images and generate summary."""
    all_metrics = []
    all_issues = []
    
    print("="*70)
    print("BATCH DIAGNOSTIC ANALYSIS")
    print("="*70)
    
    for class_name in class_names:
        class_dir = os.path.join(test_dir, class_name)
        if not os.path.exists(class_dir):
            continue
            
        images = [os.path.join(class_dir, f) for f in os.listdir(class_dir)
                 if f.lower().endswith(('.png', '.jpg', '.jpeg'))][:samples_per_class]
        
        print(f"\n{class_name}:")
        print("-" * 70)
        
        for img_path in images:
            print(f"  Analyzing: {os.path.basename(img_path)}")
            metrics, issues = diagnose_single_image(img_path, model, class_names)
            all_metrics.append({'class': class_name, **metrics})
            all_issues.extend(issues)
            
            if issues:
                print(f"    Issues: {', '.join(issues)}")
            else:
                print(f"    Status: ✓ Good")
    
    # Summary statistics
    print("\n" + "="*70)
    print("SUMMARY STATISTICS")
    print("="*70)
    
    border_ratios = [m['border_ratio'] for m in all_metrics]
    attention_stds = [m['attention_std'] for m in all_metrics]
    focus_ratios = [m['focused_ratio'] for m in all_metrics]
    
    print(f"\nBorder Focus Issue: {np.sum(np.array(border_ratios) > 1.2)}/{len(border_ratios)} images")
    print(f"  Mean border ratio: {np.mean(border_ratios):.3f}")
    
    print(f"\nDiffuse/Uncertain: {np.sum(np.array(attention_stds) < 0.15)}/{len(attention_stds)} images")
    print(f"  Mean attention std: {np.mean(attention_stds):.3f}")
    
    print(f"\nWeak Focus: {np.sum(np.array(focus_ratios) < 0.05)}/{len(focus_ratios)} images")
    print(f"  Mean focus ratio: {np.mean(focus_ratios):.3f}")
    
    print("\n" + "="*70)


# === Run Diagnostics ===
if __name__ == "__main__":
    # Run batch diagnosis on 2 samples per class
    batch_diagnosis(TEST_DIR, model, class_names, samples_per_class=2)
