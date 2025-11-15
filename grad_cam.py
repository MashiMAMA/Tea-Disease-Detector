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
LAST_CONV_LAYER_NAME = "conv2d_2"  # The last Conv2D layer in your model

# === Load Trained Model ===
model = keras.models.load_model(MODEL_PATH)
print("Model loaded successfully!\n")

# Build the model by calling it once
dummy_input = tf.zeros((1, 256, 256, 3))
_ = model(dummy_input)
print("Model built successfully!\n")

print("Available Convolutional Layers:")
for i, layer in enumerate(model.layers):
    if 'conv' in layer.name.lower():
        print(f"{i}: {layer.name}")
print(f"\nUsing layer: {LAST_CONV_LAYER_NAME}\n")

# === Get Class Names ===
class_names = sorted(os.listdir(TEST_DIR))
print(f"Classes: {class_names}\n")


def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    """
    Generate Grad-CAM heatmap for a given image.
    
    Args:
        img_array: Preprocessed image array (1, 256, 256, 3)
        model: Trained Keras model
        last_conv_layer_name: Name of the last convolutional layer
        pred_index: Class index to visualize (None = predicted class)
    
    Returns:
        heatmap: Normalized heatmap array
    """
    # Find the target layer and create submodels
    last_conv_layer_idx = None
    for idx, layer in enumerate(model.layers):
        if layer.name == last_conv_layer_name:
            last_conv_layer_idx = idx
            break
    
    if last_conv_layer_idx is None:
        raise ValueError(f"Layer {last_conv_layer_name} not found in model")
    
    # Create model up to the conv layer
    conv_model = keras.Model(
        inputs=model.layers[0].input,
        outputs=model.layers[last_conv_layer_idx].output
    )
    
    # Create model from conv layer to output
    classifier_input = keras.Input(shape=model.layers[last_conv_layer_idx].output.shape[1:])
    x = classifier_input
    for layer in model.layers[last_conv_layer_idx + 1:]:
        x = layer(x)
    classifier_model = keras.Model(inputs=classifier_input, outputs=x)
    
    # Get conv layer output
    with tf.GradientTape() as tape:
        conv_output = conv_model(img_array)
        tape.watch(conv_output)
        preds = classifier_model(conv_output)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]
    
    # Compute gradients
    grads = tape.gradient(class_channel, conv_output)
    
    # Global average pooling of gradients
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # ONLY CHANGE: Proper weighting for accurate heatmap
    conv_output_value = conv_output[0].numpy()
    pooled_grads_value = pooled_grads.numpy()
    
    # Weight each channel by the pooled gradients
    for i in range(pooled_grads_value.shape[0]):
        conv_output_value[:, :, i] *= pooled_grads_value[i]
    
    # Average over all channels to get the heatmap
    heatmap = np.mean(conv_output_value, axis=-1)
    
    # Apply ReLU and normalize
    heatmap = np.maximum(heatmap, 0)
    heatmap = heatmap / (np.max(heatmap) + 1e-10)
    
    return heatmap


def load_and_preprocess_image(img_path):
    """Load and preprocess a single image."""
    img = keras.preprocessing.image.load_img(img_path, target_size=IMG_SIZE)
    img_array = keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0  # Normalize
    return img_array


def overlay_heatmap_on_image(img_path, heatmap, alpha=0.4):
    """
    Overlay Grad-CAM heatmap on original image.
    
    Args:
        img_path: Path to original image
        heatmap: Grad-CAM heatmap array
        alpha: Transparency of heatmap overlay (0-1)
    
    Returns:
        superimposed_img: Image with heatmap overlay
    """
    # Load original image
    img = keras.preprocessing.image.load_img(img_path, target_size=IMG_SIZE)
    img = keras.preprocessing.image.img_to_array(img)
    
    # Resize heatmap to match image size (256x256)
    heatmap_resized = cv2.resize(heatmap, (IMG_SIZE[1], IMG_SIZE[0]))
    
    # Convert heatmap to RGB
    heatmap_colored = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_colored, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    # Overlay heatmap on original image
    superimposed_img = heatmap_colored * alpha + img
    superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)
    
    return superimposed_img


def visualize_gradcam(img_path, model, last_conv_layer_name, class_names):
    """
    Complete Grad-CAM visualization pipeline.
    
    Args:
        img_path: Path to image file
        model: Trained model
        last_conv_layer_name: Name of last conv layer
        class_names: List of class names
    """
    # Preprocess image
    img_array = load_and_preprocess_image(img_path)
    
    # Make prediction
    predictions = model.predict(img_array, verbose=0)
    predicted_class = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class]
    
    # Generate heatmap
    heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer_name)
    
    # Create overlay
    superimposed_img = overlay_heatmap_on_image(img_path, heatmap)
    
    # Display results
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    original_img = keras.preprocessing.image.load_img(img_path, target_size=IMG_SIZE)
    axes[0].imshow(original_img)
    axes[0].set_title("Original Image", fontsize=12, fontweight='bold')
    axes[0].axis("off")
    
    # Heatmap - display it overlaid on the original image for visualization
    heatmap_resized = cv2.resize(heatmap, (IMG_SIZE[1], IMG_SIZE[0]))
    axes[1].imshow(original_img)
    axes[1].imshow(heatmap_resized, cmap='jet', alpha=0.5)
    axes[1].set_title("Grad-CAM Heatmap", fontsize=12, fontweight='bold')
    axes[1].axis("off")
    
    # Overlay
    axes[2].imshow(superimposed_img)
    axes[2].set_title(f"Prediction: {class_names[predicted_class]}\nConfidence: {confidence:.2%}", 
                     fontsize=12, fontweight='bold')
    axes[2].axis("off")
    
    plt.tight_layout()
    plt.show()
    
    return predicted_class, confidence


# === Example: Visualize Grad-CAM for Random Test Images ===
def visualize_multiple_samples(test_dir, model, num_samples=6):
    """Visualize Grad-CAM for multiple random test images."""
    all_images = []
    
    # Collect all test images
    for class_name in class_names:
        class_dir = os.path.join(test_dir, class_name)
        if os.path.exists(class_dir):
            images = [os.path.join(class_dir, f) for f in os.listdir(class_dir) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            all_images.extend(images[:num_samples // len(class_names) + 1])
    
    # Randomly select samples
    np.random.seed(42)  # For reproducibility
    selected_images = np.random.choice(all_images, min(num_samples, len(all_images)), replace=False)
    
    print(f"{'='*60}")
    print(f"Visualizing Grad-CAM for {len(selected_images)} test images")
    print(f"{'='*60}\n")
    
    for i, img_path in enumerate(selected_images):
        print(f"[{i+1}/{len(selected_images)}] Processing: {os.path.basename(img_path)}")
        pred_class, conf = visualize_gradcam(img_path, model, LAST_CONV_LAYER_NAME, class_names)
        print(f"   Prediction: {class_names[pred_class]} ({conf:.2%})\n")


# === Analyze specific class ===
def analyze_class(test_dir, model, class_name, num_samples=3):
    """Analyze specific disease class with Grad-CAM."""
    class_dir = os.path.join(test_dir, class_name)
    
    if not os.path.exists(class_dir):
        print(f"Error: Class '{class_name}' not found!")
        print(f"Available classes: {class_names}")
        return
    
    images = [os.path.join(class_dir, f) for f in os.listdir(class_dir) 
             if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    if not images:
        print(f"No images found in {class_dir}")
        return
    
    selected_images = images[:num_samples]
    
    print(f"\n{'='*60}")
    print(f"Analyzing {class_name} - {len(selected_images)} samples")
    print(f"{'='*60}\n")
    
    for i, img_path in enumerate(selected_images):
        print(f"[{i+1}/{len(selected_images)}] Processing: {os.path.basename(img_path)}")
        pred_class, conf = visualize_gradcam(img_path, model, LAST_CONV_LAYER_NAME, class_names)
        actual_class = class_name
        is_correct = class_names[pred_class] == actual_class
        status = "✓ CORRECT" if is_correct else "✗ INCORRECT"
        print(f"   Actual: {actual_class} | Predicted: {class_names[pred_class]} ({conf:.2%}) {status}\n")


# === Run Visualization ===
if __name__ == "__main__":
    print("\n" + "="*60)
    print("GRAD-CAM VISUALIZATION OPTIONS")
    print("="*60)
    
    # Option 1: Visualize random samples from all classes
    visualize_multiple_samples(TEST_DIR, model, num_samples=6)
    
    # Option 2: Analyze a specific disease class (uncomment to use)
    # analyze_class(TEST_DIR, model, 'BrownBlight', num_samples=3)
    
    # Option 3: Visualize a specific image (uncomment to use)
    # specific_image = r"D:\Research\4 Preprocessed\Leaf_Disease_Dataset5\Test\GreenMiridBug\GreenMiridBug_1003.jpg"
    # visualize_gradcam(specific_image, model, LAST_CONV_LAYER_NAME, class_names)





































# import tensorflow as tf
# from tensorflow import keras
# import numpy as np
# import matplotlib.pyplot as plt
# import cv2
# import os

# # === Configuration ===
# MODEL_PATH = "tea_leaf_model5.h5"
# TEST_DIR = r"D:\Research\4 Preprocessed\Leaf_Disease_Dataset5\Test"
# IMG_SIZE = (256, 256)
# LAST_CONV_LAYER_NAME = "conv2d_2"  # The last Conv2D layer in your model

# # === Load Trained Model ===
# model = keras.models.load_model(MODEL_PATH)
# print("Model loaded successfully!\n")

# # Build the model by calling it once
# dummy_input = tf.zeros((1, 256, 256, 3))
# _ = model(dummy_input)
# print("Model built successfully!\n")

# print("Available Convolutional Layers:")
# for i, layer in enumerate(model.layers):
#     if 'conv' in layer.name.lower():
#         print(f"{i}: {layer.name}")
# print(f"\nUsing layer: {LAST_CONV_LAYER_NAME}\n")

# # === Get Class Names ===
# class_names = sorted(os.listdir(TEST_DIR))
# print(f"Classes: {class_names}\n")


# def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
#     """
#     Generate Grad-CAM heatmap for a given image.
    
#     Args:
#         img_array: Preprocessed image array (1, 256, 256, 3)
#         model: Trained Keras model
#         last_conv_layer_name: Name of the last convolutional layer
#         pred_index: Class index to visualize (None = predicted class)
    
#     Returns:
#         heatmap: Normalized heatmap array
#     """
#     # Find the target layer and create submodels
#     last_conv_layer_idx = None
#     for idx, layer in enumerate(model.layers):
#         if layer.name == last_conv_layer_name:
#             last_conv_layer_idx = idx
#             break
    
#     if last_conv_layer_idx is None:
#         raise ValueError(f"Layer {last_conv_layer_name} not found in model")
    
#     # Create model up to the conv layer
#     conv_model = keras.Model(
#         inputs=model.layers[0].input,
#         outputs=model.layers[last_conv_layer_idx].output
#     )
    
#     # Create model from conv layer to output
#     classifier_input = keras.Input(shape=model.layers[last_conv_layer_idx].output.shape[1:])
#     x = classifier_input
#     for layer in model.layers[last_conv_layer_idx + 1:]:
#         x = layer(x)
#     classifier_model = keras.Model(inputs=classifier_input, outputs=x)
    
#     # Get conv layer output
#     with tf.GradientTape() as tape:
#         conv_output = conv_model(img_array)
#         tape.watch(conv_output)
#         preds = classifier_model(conv_output)
#         if pred_index is None:
#             pred_index = tf.argmax(preds[0])
#         class_channel = preds[:, pred_index]
    
#     # Compute gradients
#     grads = tape.gradient(class_channel, conv_output)
    
#     # Global average pooling of gradients
#     pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
#     # Weight the conv output by gradients - FIX APPLIED HERE
#     conv_output = conv_output[0]
#     heatmap = tf.reduce_sum(tf.multiply(conv_output, pooled_grads), axis=-1)
    
#     # Normalize heatmap between 0 and 1
#     heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
#     return heatmap.numpy()


# def load_and_preprocess_image(img_path):
#     """Load and preprocess a single image."""
#     img = keras.preprocessing.image.load_img(img_path, target_size=IMG_SIZE)
#     img_array = keras.preprocessing.image.img_to_array(img)
#     img_array = np.expand_dims(img_array, axis=0)
#     img_array = img_array / 255.0  # Normalize
#     return img_array


# def overlay_heatmap_on_image(img_path, heatmap, alpha=0.4):
#     """
#     Overlay Grad-CAM heatmap on original image.
    
#     Args:
#         img_path: Path to original image
#         heatmap: Grad-CAM heatmap array
#         alpha: Transparency of heatmap overlay (0-1)
    
#     Returns:
#         superimposed_img: Image with heatmap overlay
#     """
#     # Load original image
#     img = keras.preprocessing.image.load_img(img_path, target_size=IMG_SIZE)
#     img = keras.preprocessing.image.img_to_array(img)
    
#     # Resize heatmap to match image size (256x256)
#     heatmap_resized = cv2.resize(heatmap, (IMG_SIZE[1], IMG_SIZE[0]))
    
#     # Convert heatmap to RGB
#     heatmap_colored = np.uint8(255 * heatmap_resized)
#     heatmap_colored = cv2.applyColorMap(heatmap_colored, cv2.COLORMAP_JET)
#     heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
#     # Overlay heatmap on original image
#     superimposed_img = heatmap_colored * alpha + img
#     superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)
    
#     return superimposed_img


# def visualize_gradcam(img_path, model, last_conv_layer_name, class_names):
#     """
#     Complete Grad-CAM visualization pipeline.
    
#     Args:
#         img_path: Path to image file
#         model: Trained model
#         last_conv_layer_name: Name of last conv layer
#         class_names: List of class names
#     """
#     # Preprocess image
#     img_array = load_and_preprocess_image(img_path)
    
#     # Make prediction
#     predictions = model.predict(img_array, verbose=0)
#     predicted_class = np.argmax(predictions[0])
#     confidence = predictions[0][predicted_class]
    
#     # Generate heatmap
#     heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer_name)
    
#     # Create overlay
#     superimposed_img = overlay_heatmap_on_image(img_path, heatmap)
    
#     # Display results
#     fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
#     # Original image
#     original_img = keras.preprocessing.image.load_img(img_path, target_size=IMG_SIZE)
#     axes[0].imshow(original_img)
#     axes[0].set_title("Original Image", fontsize=12, fontweight='bold')
#     axes[0].axis("off")
    
#     # Heatmap - display it overlaid on the original image for visualization
#     heatmap_resized = cv2.resize(heatmap, (IMG_SIZE[1], IMG_SIZE[0]))
#     axes[1].imshow(original_img)
#     axes[1].imshow(heatmap_resized, cmap='jet', alpha=0.5)
#     axes[1].set_title("Grad-CAM Heatmap", fontsize=12, fontweight='bold')
#     axes[1].axis("off")
    
#     # Overlay
#     axes[2].imshow(superimposed_img)
#     axes[2].set_title(f"Prediction: {class_names[predicted_class]}\nConfidence: {confidence:.2%}", 
#                      fontsize=12, fontweight='bold')
#     axes[2].axis("off")
    
#     plt.tight_layout()
#     plt.show()
    
#     return predicted_class, confidence


# # === Example: Visualize Grad-CAM for Random Test Images ===
# def visualize_multiple_samples(test_dir, model, num_samples=6):
#     """Visualize Grad-CAM for multiple random test images."""
#     all_images = []
    
#     # Collect all test images
#     for class_name in class_names:
#         class_dir = os.path.join(test_dir, class_name)
#         if os.path.exists(class_dir):
#             images = [os.path.join(class_dir, f) for f in os.listdir(class_dir) 
#                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
#             all_images.extend(images[:num_samples // len(class_names) + 1])
    
#     # Randomly select samples
#     np.random.seed(42)  # For reproducibility
#     selected_images = np.random.choice(all_images, min(num_samples, len(all_images)), replace=False)
    
#     print(f"{'='*60}")
#     print(f"Visualizing Grad-CAM for {len(selected_images)} test images")
#     print(f"{'='*60}\n")
    
#     for i, img_path in enumerate(selected_images):
#         print(f"[{i+1}/{len(selected_images)}] Processing: {os.path.basename(img_path)}")
#         pred_class, conf = visualize_gradcam(img_path, model, LAST_CONV_LAYER_NAME, class_names)
#         print(f"   Prediction: {class_names[pred_class]} ({conf:.2%})\n")


# # === Analyze specific class ===
# def analyze_class(test_dir, model, class_name, num_samples=3):
#     """Analyze specific disease class with Grad-CAM."""
#     class_dir = os.path.join(test_dir, class_name)
    
#     if not os.path.exists(class_dir):
#         print(f"Error: Class '{class_name}' not found!")
#         print(f"Available classes: {class_names}")
#         return
    
#     images = [os.path.join(class_dir, f) for f in os.listdir(class_dir) 
#              if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
#     if not images:
#         print(f"No images found in {class_dir}")
#         return
    
#     selected_images = images[:num_samples]
    
#     print(f"\n{'='*60}")
#     print(f"Analyzing {class_name} - {len(selected_images)} samples")
#     print(f"{'='*60}\n")
    
#     for i, img_path in enumerate(selected_images):
#         print(f"[{i+1}/{len(selected_images)}] Processing: {os.path.basename(img_path)}")
#         pred_class, conf = visualize_gradcam(img_path, model, LAST_CONV_LAYER_NAME, class_names)
#         actual_class = class_name
#         is_correct = class_names[pred_class] == actual_class
#         status = "✓ CORRECT" if is_correct else "✗ INCORRECT"
#         print(f"   Actual: {actual_class} | Predicted: {class_names[pred_class]} ({conf:.2%}) {status}\n")


# # === Run Visualization ===
# if __name__ == "__main__":
#     print("\n" + "="*60)
#     print("GRAD-CAM VISUALIZATION OPTIONS")
#     print("="*60)
    
#     # Option 1: Visualize random samples from all classes
#     visualize_multiple_samples(TEST_DIR, model, num_samples=6)
    
#     # Option 2: Analyze a specific disease class (uncomment to use)
#     # analyze_class(TEST_DIR, model, 'BrownBlight', num_samples=3)
    
#     # Option 3: Visualize a specific image (uncomment to use)
#     # specific_image = r"D:\Research\4 Preprocessed\Leaf_Disease_Dataset5\Test\GreenMiridBug\GreenMiridBug_1003.jpg"
#     # visualize_gradcam(specific_image, model, LAST_CONV_LAYER_NAME, class_names)









































# import tensorflow as tf
# from tensorflow import keras
# import numpy as np
# import matplotlib.pyplot as plt
# import cv2
# import os

# # === Configuration ===
# MODEL_PATH = "tea_leaf_model5.h5"
# TEST_DIR = r"D:\Research\4 Preprocessed\Leaf_Disease_Dataset5\Test"
# IMG_SIZE = (256, 256)
# LAST_CONV_LAYER_NAME = "conv2d_2"  # The last Conv2D layer in your model

# # === Load Trained Model ===
# model = keras.models.load_model(MODEL_PATH)
# print("Model loaded successfully!\n")

# # Build the model by calling it once
# dummy_input = tf.zeros((1, 256, 256, 3))
# _ = model(dummy_input)
# print("Model built successfully!\n")

# print("Available Convolutional Layers:")
# for i, layer in enumerate(model.layers):
#     if 'conv' in layer.name.lower():
#         print(f"{i}: {layer.name}")
# print(f"\nUsing layer: {LAST_CONV_LAYER_NAME}\n")

# # === Get Class Names ===
# class_names = sorted(os.listdir(TEST_DIR))
# print(f"Classes: {class_names}\n")


# def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
#     """
#     Generate Grad-CAM heatmap for a given image.
    
#     Args:
#         img_array: Preprocessed image array (1, 256, 256, 3)
#         model: Trained Keras model
#         last_conv_layer_name: Name of the last convolutional layer
#         pred_index: Class index to visualize (None = predicted class)
    
#     Returns:
#         heatmap: Normalized heatmap array
#     """
#     # Find the target layer and create submodels
#     last_conv_layer_idx = None
#     for idx, layer in enumerate(model.layers):
#         if layer.name == last_conv_layer_name:
#             last_conv_layer_idx = idx
#             break
    
#     if last_conv_layer_idx is None:
#         raise ValueError(f"Layer {last_conv_layer_name} not found in model")
    
#     # Create model up to the conv layer
#     conv_model = keras.Model(
#         inputs=model.layers[0].input,
#         outputs=model.layers[last_conv_layer_idx].output
#     )
    
#     # Create model from conv layer to output
#     classifier_input = keras.Input(shape=model.layers[last_conv_layer_idx].output.shape[1:])
#     x = classifier_input
#     for layer in model.layers[last_conv_layer_idx + 1:]:
#         x = layer(x)
#     classifier_model = keras.Model(inputs=classifier_input, outputs=x)
    
#     # Get conv layer output
#     with tf.GradientTape() as tape:
#         conv_output = conv_model(img_array)
#         tape.watch(conv_output)
#         preds = classifier_model(conv_output)
#         if pred_index is None:
#             pred_index = tf.argmax(preds[0])
#         class_channel = preds[:, pred_index]
    
#     # Compute gradients
#     grads = tape.gradient(class_channel, conv_output)
    
#     # Global average pooling of gradients
#     pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
#     # Weight the conv output by gradients - FIX APPLIED HERE
#     conv_output = conv_output[0]
#     heatmap = tf.reduce_sum(tf.multiply(conv_output, pooled_grads), axis=-1)
    
#     # Normalize heatmap between 0 and 1
#     heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
#     return heatmap.numpy()


# def load_and_preprocess_image(img_path):
#     """Load and preprocess a single image."""
#     img = keras.preprocessing.image.load_img(img_path, target_size=IMG_SIZE)
#     img_array = keras.preprocessing.image.img_to_array(img)
#     img_array = np.expand_dims(img_array, axis=0)
#     img_array = img_array / 255.0  # Normalize
#     return img_array


# def overlay_heatmap_on_image(img_path, heatmap, alpha=0.4):
#     """
#     Overlay Grad-CAM heatmap on original image.
    
#     Args:
#         img_path: Path to original image
#         heatmap: Grad-CAM heatmap array
#         alpha: Transparency of heatmap overlay (0-1)
    
#     Returns:
#         superimposed_img: Image with heatmap overlay
#     """
#     # Load original image
#     img = keras.preprocessing.image.load_img(img_path)
#     img = keras.preprocessing.image.img_to_array(img)
    
#     # Resize heatmap to match image size
#     heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    
#     # Convert heatmap to RGB
#     heatmap = np.uint8(255 * heatmap)
#     heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
#     heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
#     # Overlay heatmap on original image
#     superimposed_img = heatmap * alpha + img
#     superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)
    
#     return superimposed_img


# def visualize_gradcam(img_path, model, last_conv_layer_name, class_names):
#     """
#     Complete Grad-CAM visualization pipeline.
    
#     Args:
#         img_path: Path to image file
#         model: Trained model
#         last_conv_layer_name: Name of last conv layer
#         class_names: List of class names
#     """
#     # Preprocess image
#     img_array = load_and_preprocess_image(img_path)
    
#     # Make prediction
#     predictions = model.predict(img_array, verbose=0)
#     predicted_class = np.argmax(predictions[0])
#     confidence = predictions[0][predicted_class]
    
#     # Generate heatmap
#     heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer_name)
    
#     # Create overlay
#     superimposed_img = overlay_heatmap_on_image(img_path, heatmap)
    
#     # Display results
#     fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
#     # Original image
#     original_img = keras.preprocessing.image.load_img(img_path)
#     axes[0].imshow(original_img)
#     axes[0].set_title("Original Image", fontsize=12, fontweight='bold')
#     axes[0].axis("off")
    
#     # Heatmap
#     axes[1].imshow(heatmap, cmap='jet')
#     axes[1].set_title("Grad-CAM Heatmap", fontsize=12, fontweight='bold')
#     axes[1].axis("off")
    
#     # Overlay
#     axes[2].imshow(superimposed_img)
#     axes[2].set_title(f"Prediction: {class_names[predicted_class]}\nConfidence: {confidence:.2%}", 
#                      fontsize=12, fontweight='bold')
#     axes[2].axis("off")
    
#     plt.tight_layout()
#     plt.show()
    
#     return predicted_class, confidence


# # === Example: Visualize Grad-CAM for Random Test Images ===
# def visualize_multiple_samples(test_dir, model, num_samples=6):
#     """Visualize Grad-CAM for multiple random test images."""
#     all_images = []
    
#     # Collect all test images
#     for class_name in class_names:
#         class_dir = os.path.join(test_dir, class_name)
#         if os.path.exists(class_dir):
#             images = [os.path.join(class_dir, f) for f in os.listdir(class_dir) 
#                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
#             all_images.extend(images[:num_samples // len(class_names) + 1])
    
#     # Randomly select samples
#     np.random.seed(42)  # For reproducibility
#     selected_images = np.random.choice(all_images, min(num_samples, len(all_images)), replace=False)
    
#     print(f"{'='*60}")
#     print(f"Visualizing Grad-CAM for {len(selected_images)} test images")
#     print(f"{'='*60}\n")
    
#     for i, img_path in enumerate(selected_images):
#         print(f"[{i+1}/{len(selected_images)}] Processing: {os.path.basename(img_path)}")
#         pred_class, conf = visualize_gradcam(img_path, model, LAST_CONV_LAYER_NAME, class_names)
#         print(f"   Prediction: {class_names[pred_class]} ({conf:.2%})\n")


# # === Analyze specific class ===
# def analyze_class(test_dir, model, class_name, num_samples=3):
#     """Analyze specific disease class with Grad-CAM."""
#     class_dir = os.path.join(test_dir, class_name)
    
#     if not os.path.exists(class_dir):
#         print(f"Error: Class '{class_name}' not found!")
#         print(f"Available classes: {class_names}")
#         return
    
#     images = [os.path.join(class_dir, f) for f in os.listdir(class_dir) 
#              if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
#     if not images:
#         print(f"No images found in {class_dir}")
#         return
    
#     selected_images = images[:num_samples]
    
#     print(f"\n{'='*60}")
#     print(f"Analyzing {class_name} - {len(selected_images)} samples")
#     print(f"{'='*60}\n")
    
#     for i, img_path in enumerate(selected_images):
#         print(f"[{i+1}/{len(selected_images)}] Processing: {os.path.basename(img_path)}")
#         pred_class, conf = visualize_gradcam(img_path, model, LAST_CONV_LAYER_NAME, class_names)
#         actual_class = class_name
#         is_correct = class_names[pred_class] == actual_class
#         status = "✓ CORRECT" if is_correct else "✗ INCORRECT"
#         print(f"   Actual: {actual_class} | Predicted: {class_names[pred_class]} ({conf:.2%}) {status}\n")


# # === Run Visualization ===
# if __name__ == "__main__":
#     print("\n" + "="*60)
#     print("GRAD-CAM VISUALIZATION OPTIONS")
#     print("="*60)
    
#     # Option 1: Visualize random samples from all classes
#     visualize_multiple_samples(TEST_DIR, model, num_samples=6)
    
#     # Option 2: Analyze a specific disease class (uncomment to use)
#     # analyze_class(TEST_DIR, model, 'BrownBlight', num_samples=3)
    
#     # Option 3: Visualize a specific image (uncomment to use)
#     # specific_image = r"D:\Research\4 Preprocessed\Leaf_Disease_Dataset5\Test\GreenMiridBug\GreenMiridBug_1003.jpg"
#     # visualize_gradcam(specific_image, model, LAST_CONV_LAYER_NAME, class_names)








































# import tensorflow as tf
# from tensorflow import keras
# import numpy as np
# import matplotlib.pyplot as plt
# import cv2
# import os

# # === Configuration ===
# MODEL_PATH = "tea_leaf_model5.h5"
# TEST_DIR = r"D:\Research\4 Preprocessed\Leaf_Disease_Dataset5\Test"
# IMG_SIZE = (256, 256)
# LAST_CONV_LAYER_NAME = "conv2d_2"  # The last Conv2D layer in your model

# # === Load Trained Model ===
# model = keras.models.load_model(MODEL_PATH)
# print("Model loaded successfully!\n")

# # Build the model by calling it once
# dummy_input = tf.zeros((1, 256, 256, 3))
# _ = model(dummy_input)
# print("Model built successfully!\n")

# print("Available Convolutional Layers:")
# for i, layer in enumerate(model.layers):
#     if 'conv' in layer.name.lower():
#         print(f"{i}: {layer.name}")
# print(f"\nUsing layer: {LAST_CONV_LAYER_NAME}\n")

# # === Get Class Names ===
# class_names = sorted(os.listdir(TEST_DIR))
# print(f"Classes: {class_names}\n")


# def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
#     """
#     Generate Grad-CAM heatmap for a given image.
    
#     Args:
#         img_array: Preprocessed image array (1, 256, 256, 3)
#         model: Trained Keras model
#         last_conv_layer_name: Name of the last convolutional layer
#         pred_index: Class index to visualize (None = predicted class)
    
#     Returns:
#         heatmap: Normalized heatmap array
#     """
#     # Find the target layer and create submodels
#     last_conv_layer_idx = None
#     for idx, layer in enumerate(model.layers):
#         if layer.name == last_conv_layer_name:
#             last_conv_layer_idx = idx
#             break
    
#     if last_conv_layer_idx is None:
#         raise ValueError(f"Layer {last_conv_layer_name} not found in model")
    
#     # Create model up to the conv layer
#     conv_model = keras.Model(
#         inputs=model.layers[0].input,
#         outputs=model.layers[last_conv_layer_idx].output
#     )
    
#     # Create model from conv layer to output
#     classifier_input = keras.Input(shape=model.layers[last_conv_layer_idx].output.shape[1:])
#     x = classifier_input
#     for layer in model.layers[last_conv_layer_idx + 1:]:
#         x = layer(x)
#     classifier_model = keras.Model(inputs=classifier_input, outputs=x)
    
#     # Get conv layer output
#     with tf.GradientTape() as tape:
#         conv_output = conv_model(img_array)
#         tape.watch(conv_output)
#         preds = classifier_model(conv_output)
#         if pred_index is None:
#             pred_index = tf.argmax(preds[0])
#         class_channel = preds[:, pred_index]
    
#     # Compute gradients
#     grads = tape.gradient(class_channel, conv_output)
    
#     # Global average pooling of gradients
#     pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
#     # Weight the conv output by gradients
#     conv_output = conv_output[0]
#     heatmap = conv_output @ pooled_grads[..., tf.newaxis]
#     heatmap = tf.squeeze(heatmap)
    
#     # Normalize heatmap between 0 and 1
#     heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
#     return heatmap.numpy()


# def load_and_preprocess_image(img_path):
#     """Load and preprocess a single image."""
#     img = keras.preprocessing.image.load_img(img_path, target_size=IMG_SIZE)
#     img_array = keras.preprocessing.image.img_to_array(img)
#     img_array = np.expand_dims(img_array, axis=0)
#     img_array = img_array / 255.0  # Normalize
#     return img_array


# def overlay_heatmap_on_image(img_path, heatmap, alpha=0.4):
#     """
#     Overlay Grad-CAM heatmap on original image.
    
#     Args:
#         img_path: Path to original image
#         heatmap: Grad-CAM heatmap array
#         alpha: Transparency of heatmap overlay (0-1)
    
#     Returns:
#         superimposed_img: Image with heatmap overlay
#     """
#     # Load original image
#     img = keras.preprocessing.image.load_img(img_path)
#     img = keras.preprocessing.image.img_to_array(img)
    
#     # Resize heatmap to match image size
#     heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    
#     # Convert heatmap to RGB
#     heatmap = np.uint8(255 * heatmap)
#     heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
#     heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
#     # Overlay heatmap on original image
#     superimposed_img = heatmap * alpha + img
#     superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)
    
#     return superimposed_img


# def visualize_gradcam(img_path, model, last_conv_layer_name, class_names):
#     """
#     Complete Grad-CAM visualization pipeline.
    
#     Args:
#         img_path: Path to image file
#         model: Trained model
#         last_conv_layer_name: Name of last conv layer
#         class_names: List of class names
#     """
#     # Preprocess image
#     img_array = load_and_preprocess_image(img_path)
    
#     # Make prediction
#     predictions = model.predict(img_array, verbose=0)
#     predicted_class = np.argmax(predictions[0])
#     confidence = predictions[0][predicted_class]
    
#     # Generate heatmap
#     heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer_name)
    
#     # Create overlay
#     superimposed_img = overlay_heatmap_on_image(img_path, heatmap)
    
#     # Display results
#     fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
#     # Original image
#     original_img = keras.preprocessing.image.load_img(img_path)
#     axes[0].imshow(original_img)
#     axes[0].set_title("Original Image", fontsize=12, fontweight='bold')
#     axes[0].axis("off")
    
#     # Heatmap
#     axes[1].imshow(heatmap, cmap='jet')
#     axes[1].set_title("Grad-CAM Heatmap", fontsize=12, fontweight='bold')
#     axes[1].axis("off")
    
#     # Overlay
#     axes[2].imshow(superimposed_img)
#     axes[2].set_title(f"Prediction: {class_names[predicted_class]}\nConfidence: {confidence:.2%}", 
#                      fontsize=12, fontweight='bold')
#     axes[2].axis("off")
    
#     plt.tight_layout()
#     plt.show()
    
#     return predicted_class, confidence


# # === Example: Visualize Grad-CAM for Random Test Images ===
# def visualize_multiple_samples(test_dir, model, num_samples=6):
#     """Visualize Grad-CAM for multiple random test images."""
#     all_images = []
    
#     # Collect all test images
#     for class_name in class_names:
#         class_dir = os.path.join(test_dir, class_name)
#         if os.path.exists(class_dir):
#             images = [os.path.join(class_dir, f) for f in os.listdir(class_dir) 
#                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
#             all_images.extend(images[:num_samples // len(class_names) + 1])
    
#     # Randomly select samples
#     np.random.seed(42)  # For reproducibility
#     selected_images = np.random.choice(all_images, min(num_samples, len(all_images)), replace=False)
    
#     print(f"{'='*60}")
#     print(f"Visualizing Grad-CAM for {len(selected_images)} test images")
#     print(f"{'='*60}\n")
    
#     for i, img_path in enumerate(selected_images):
#         print(f"[{i+1}/{len(selected_images)}] Processing: {os.path.basename(img_path)}")
#         pred_class, conf = visualize_gradcam(img_path, model, LAST_CONV_LAYER_NAME, class_names)
#         print(f"   Prediction: {class_names[pred_class]} ({conf:.2%})\n")


# # === Analyze specific class ===
# def analyze_class(test_dir, model, class_name, num_samples=3):
#     """Analyze specific disease class with Grad-CAM."""
#     class_dir = os.path.join(test_dir, class_name)
    
#     if not os.path.exists(class_dir):
#         print(f"Error: Class '{class_name}' not found!")
#         print(f"Available classes: {class_names}")
#         return
    
#     images = [os.path.join(class_dir, f) for f in os.listdir(class_dir) 
#              if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
#     if not images:
#         print(f"No images found in {class_dir}")
#         return
    
#     selected_images = images[:num_samples]
    
#     print(f"\n{'='*60}")
#     print(f"Analyzing {class_name} - {len(selected_images)} samples")
#     print(f"{'='*60}\n")
    
#     for i, img_path in enumerate(selected_images):
#         print(f"[{i+1}/{len(selected_images)}] Processing: {os.path.basename(img_path)}")
#         pred_class, conf = visualize_gradcam(img_path, model, LAST_CONV_LAYER_NAME, class_names)
#         actual_class = class_name
#         is_correct = class_names[pred_class] == actual_class
#         status = "✓ CORRECT" if is_correct else "✗ INCORRECT"
#         print(f"   Actual: {actual_class} | Predicted: {class_names[pred_class]} ({conf:.2%}) {status}\n")


# # === Run Visualization ===
# if __name__ == "__main__":
#     print("\n" + "="*60)
#     print("GRAD-CAM VISUALIZATION OPTIONS")
#     print("="*60)
    
#     # Option 1: Visualize random samples from all classes
#     visualize_multiple_samples(TEST_DIR, model, num_samples=6)
    
#     # Option 2: Analyze a specific disease class (uncomment to use)
#     # analyze_class(TEST_DIR, model, 'BrownBlight', num_samples=3)
    
#     # Option 3: Visualize a specific image (uncomment to use)
#     # specific_image = r"D:\Research\4 Preprocessed\Leaf_Disease_Dataset5\Test\GreenMiridBug\GreenMiridBug_1003.jpg"
#     # visualize_gradcam(specific_image, model, LAST_CONV_LAYER_NAME, class_names)