# pyright: reportMissingImports=false
# Improved Training Script for Tea Leaf Disease Classification
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import matplotlib.pyplot as plt
import numpy as np
import os

# === Directories ===
BASE_DIR = r"D:\Research\4 Preprocessed\Leaf_Disease_Dataset5"
TRAIN_DIR = os.path.join(BASE_DIR, "Train")
VAL_DIR = os.path.join(BASE_DIR, "Validation")
TEST_DIR = os.path.join(BASE_DIR, "Test")

# === Constants ===
IMG_SIZE = (224, 224)  # Reduced for better memory usage
BATCH_SIZE = 32
SEED = 42
EPOCHS = 30

print("="*70)
print("IMPROVED TEA LEAF DISEASE CLASSIFICATION MODEL")
print("="*70)

# === Load Datasets ===
print("\n[1/6] Loading datasets...")
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    TRAIN_DIR,
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical'  # Changed for better loss computation
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    VAL_DIR,
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical'
)

test_ds = tf.keras.preprocessing.image_dataset_from_directory(
    TEST_DIR,
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical'
)

class_names = train_ds.class_names
num_classes = len(class_names)
print(f"Classes detected: {class_names}")
print(f"Number of classes: {num_classes}")

# === Normalize Images ===
print("\n[2/6] Normalizing images...")
normalization_layer = layers.Rescaling(1./255)

train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))
test_ds = test_ds.map(lambda x, y: (normalization_layer(x), y))

# # Prefetch for performance
# AUTOTUNE = tf.data.AUTOTUNE
# train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
# val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
# test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)

# === Enhanced Data Augmentation ===
print("\n[3/6] Setting up data augmentation...")
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.3),
    layers.RandomZoom(0.2),
    layers.RandomContrast(0.2),
    layers.RandomBrightness(0.2),
], name="data_augmentation")

# === OPTION 1: Improved Custom CNN ===
def create_improved_cnn():
    """Deeper CNN with better feature extraction."""
    model = models.Sequential([
        layers.Input(shape=(224, 224, 3)),
        data_augmentation,

        # Block 1
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        # Block 2
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        # Block 3
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        # Block 4
        layers.Conv2D(512, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(512, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        # Classification head
        layers.GlobalAveragePooling2D(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation='softmax')
    ], name="improved_cnn")
    
    return model


# === OPTION 2: Transfer Learning (RECOMMENDED) ===
def create_transfer_learning_model():
    """Using pretrained EfficientNetB0 for better feature extraction."""
    # Load pretrained base
    base_model = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights='imagenet',
        input_shape=(224, 224, 3)
    )
    
    # Freeze base model initially
    base_model.trainable = False
    
    model = models.Sequential([
        layers.Input(shape=(224, 224, 3)),
        data_augmentation,
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ], name="efficientnet_transfer")
    
    return model, base_model


# === Choose Model ===
print("\n[4/6] Building model...")
print("\nSelect model architecture:")
print("1. Improved Custom CNN (trains from scratch)")
print("2. Transfer Learning with EfficientNetB0 (RECOMMENDED)")

model_choice = input("Enter choice (1 or 2, default=2): ").strip() or "2"

if model_choice == "1":
    print("\nBuilding Improved Custom CNN...")
    model = create_improved_cnn()
    use_transfer = False
else:
    print("\nBuilding Transfer Learning Model...")
    model, base_model = create_transfer_learning_model()
    use_transfer = True

# === Compile Model ===
print("\n[5/6] Compiling model...")
initial_learning_rate = 0.001 if model_choice == "1" else 0.0001

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=initial_learning_rate),
    loss='categorical_crossentropy',
    metrics=['accuracy', keras.metrics.TopKCategoricalAccuracy(k=3, name='top_3_accuracy')]
)

model.summary()

# === Callbacks ===
callbacks = [
    EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-7,
        verbose=1
    ),
    ModelCheckpoint(
        'best_tea_leaf_model.keras',  # Changed from .h5 to .keras
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]

# === Training Phase 1 ===
print("\n[6/6] Starting training...")
print("\n" + "="*70)
print("PHASE 1: Initial Training")
print("="*70)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

# === Training Phase 2: Fine-tuning (Transfer Learning Only) ===
if use_transfer:
    print("\n" + "="*70)
    print("PHASE 2: Fine-tuning (Unfreezing base model)")
    print("="*70)
    
    # Unfreeze base model
    base_model.trainable = True
    
    # Freeze first 100 layers, fine-tune the rest
    for layer in base_model.layers[:100]:
        layer.trainable = False
    
    # Recompile with lower learning rate
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5),
        loss='categorical_crossentropy',
        metrics=['accuracy', keras.metrics.TopKCategoricalAccuracy(k=3, name='top_3_accuracy')]
    )
    
    print(f"\nTrainable layers: {sum([1 for layer in model.layers if layer.trainable])}")
    
    # Continue training
    history_finetune = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=20,
        initial_epoch=len(history.history['loss']),
        callbacks=callbacks,
        verbose=1
    )

# === Evaluation ===
print("\n" + "="*70)
print("FINAL EVALUATION ON TEST SET")
print("="*70)

test_loss, test_acc, test_top3 = model.evaluate(test_ds, verbose=1)
print(f"\nTest Accuracy: {test_acc:.4f}")
print(f"Test Top-3 Accuracy: {test_top3:.4f}")
print(f"Test Loss: {test_loss:.4f}")

# === Save Model ===
model.save("tea_leaf_model_improved.keras")  # Changed from .h5 to .keras
print("\n✓ Model saved as: tea_leaf_model_improved.keras")

# === Plot Training History ===
print("\n[7/7] Generating training plots...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy
axes[0].plot(history.history['accuracy'], label='Train Accuracy')
axes[0].plot(history.history['val_accuracy'], label='Val Accuracy')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].set_title('Model Accuracy')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Loss
axes[1].plot(history.history['loss'], label='Train Loss')
axes[1].plot(history.history['val_loss'], label='Val Loss')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].set_title('Model Loss')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_history_improved.png', dpi=150)
print("✓ Training plots saved as: training_history_improved.png")
plt.show()

print("\n" + "="*70)
print("TRAINING COMPLETE!")
print("="*70)
print("\nNext steps:")
print("1. Run gradcam_diagnostics.py again to check improvements")
print("2. Update MODEL_PATH in grad_cam.py to 'tea_leaf_model_improved.keras'")
print("3. Compare new Grad-CAM visualizations")











































# # Improved Training Script for Tea Leaf Disease Classification
# import tensorflow as tf
# from tensorflow import keras
# from tensorflow.keras import layers, models
# from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
# import matplotlib.pyplot as plt
# import numpy as np
# import os

# # === Directories ===
# BASE_DIR = r"D:\Research\4 Preprocessed\Leaf_Disease_Dataset5"
# TRAIN_DIR = os.path.join(BASE_DIR, "Train")
# VAL_DIR = os.path.join(BASE_DIR, "Validation")
# TEST_DIR = os.path.join(BASE_DIR, "Test")

# # === Constants ===
# IMG_SIZE = (224, 224)  # Reduced for better memory usage
# BATCH_SIZE = 32
# SEED = 42
# EPOCHS = 50

# print("="*70)
# print("IMPROVED TEA LEAF DISEASE CLASSIFICATION MODEL")
# print("="*70)

# # === Load Datasets ===
# print("\n[1/6] Loading datasets...")
# train_ds = tf.keras.preprocessing.image_dataset_from_directory(
#     TRAIN_DIR,
#     seed=SEED,
#     image_size=IMG_SIZE,
#     batch_size=BATCH_SIZE,
#     label_mode='categorical'  # Changed for better loss computation
# )

# val_ds = tf.keras.preprocessing.image_dataset_from_directory(
#     VAL_DIR,
#     seed=SEED,
#     image_size=IMG_SIZE,
#     batch_size=BATCH_SIZE,
#     label_mode='categorical'
# )

# test_ds = tf.keras.preprocessing.image_dataset_from_directory(
#     TEST_DIR,
#     seed=SEED,
#     image_size=IMG_SIZE,
#     batch_size=BATCH_SIZE,
#     label_mode='categorical'
# )

# class_names = train_ds.class_names
# num_classes = len(class_names)
# print(f"Classes detected: {class_names}")
# print(f"Number of classes: {num_classes}")

# # === Normalize Images ===
# print("\n[2/6] Normalizing images...")
# normalization_layer = layers.Rescaling(1./255)

# train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
# val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))
# test_ds = test_ds.map(lambda x, y: (normalization_layer(x), y))

# # Prefetch for performance
# AUTOTUNE = tf.data.AUTOTUNE
# train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
# val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
# test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)

# # === Enhanced Data Augmentation ===
# print("\n[3/6] Setting up data augmentation...")
# data_augmentation = keras.Sequential([
#     layers.RandomFlip("horizontal_and_vertical"),
#     layers.RandomRotation(0.3),
#     layers.RandomZoom(0.2),
#     layers.RandomContrast(0.2),
#     layers.RandomBrightness(0.2),
# ], name="data_augmentation")

# # === OPTION 1: Improved Custom CNN ===
# def create_improved_cnn():
#     """Deeper CNN with better feature extraction."""
#     model = models.Sequential([
#         layers.Input(shape=(224, 224, 3)),
#         data_augmentation,

#         # Block 1
#         layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
#         layers.BatchNormalization(),
#         layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
#         layers.BatchNormalization(),
#         layers.MaxPooling2D(2, 2),
#         layers.Dropout(0.25),

#         # Block 2
#         layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
#         layers.BatchNormalization(),
#         layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
#         layers.BatchNormalization(),
#         layers.MaxPooling2D(2, 2),
#         layers.Dropout(0.25),

#         # Block 3
#         layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
#         layers.BatchNormalization(),
#         layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
#         layers.BatchNormalization(),
#         layers.MaxPooling2D(2, 2),
#         layers.Dropout(0.25),

#         # Block 4
#         layers.Conv2D(512, (3, 3), activation='relu', padding='same'),
#         layers.BatchNormalization(),
#         layers.Conv2D(512, (3, 3), activation='relu', padding='same'),
#         layers.BatchNormalization(),
#         layers.MaxPooling2D(2, 2),
#         layers.Dropout(0.25),

#         # Classification head
#         layers.GlobalAveragePooling2D(),
#         layers.Dense(512, activation='relu'),
#         layers.BatchNormalization(),
#         layers.Dropout(0.5),
#         layers.Dense(256, activation='relu'),
#         layers.BatchNormalization(),
#         layers.Dropout(0.4),
#         layers.Dense(num_classes, activation='softmax')
#     ], name="improved_cnn")
    
#     return model


# # === OPTION 2: Transfer Learning (RECOMMENDED) ===
# def create_transfer_learning_model():
#     """Using pretrained EfficientNetB0 for better feature extraction."""
#     # Load pretrained base
#     base_model = tf.keras.applications.EfficientNetB0(
#         include_top=False,
#         weights='imagenet',
#         input_shape=(224, 224, 3)
#     )
    
#     # Freeze base model initially
#     base_model.trainable = False
    
#     model = models.Sequential([
#         layers.Input(shape=(224, 224, 3)),
#         data_augmentation,
#         base_model,
#         layers.GlobalAveragePooling2D(),
#         layers.BatchNormalization(),
#         layers.Dense(512, activation='relu'),
#         layers.Dropout(0.5),
#         layers.Dense(256, activation='relu'),
#         layers.Dropout(0.3),
#         layers.Dense(num_classes, activation='softmax')
#     ], name="efficientnet_transfer")
    
#     return model, base_model


# # === Choose Model ===
# print("\n[4/6] Building model...")
# print("\nSelect model architecture:")
# print("1. Improved Custom CNN (trains from scratch)")
# print("2. Transfer Learning with EfficientNetB0 (RECOMMENDED)")

# model_choice = input("Enter choice (1 or 2, default=2): ").strip() or "2"

# if model_choice == "1":
#     print("\nBuilding Improved Custom CNN...")
#     model = create_improved_cnn()
#     use_transfer = False
# else:
#     print("\nBuilding Transfer Learning Model...")
#     model, base_model = create_transfer_learning_model()
#     use_transfer = True

# # === Compile Model ===
# print("\n[5/6] Compiling model...")
# initial_learning_rate = 0.001 if model_choice == "1" else 0.0001

# model.compile(
#     optimizer=keras.optimizers.Adam(learning_rate=initial_learning_rate),
#     loss='categorical_crossentropy',
#     metrics=['accuracy', keras.metrics.TopKCategoricalAccuracy(k=3, name='top_3_accuracy')]
# )

# model.summary()

# # === Callbacks ===
# callbacks = [
#     EarlyStopping(
#         monitor='val_loss',
#         patience=10,
#         restore_best_weights=True,
#         verbose=1
#     ),
#     ReduceLROnPlateau(
#         monitor='val_loss',
#         factor=0.5,
#         patience=5,
#         min_lr=1e-7,
#         verbose=1
#     ),
#     ModelCheckpoint(
#         'best_tea_leaf_model.h5',
#         monitor='val_accuracy',
#         save_best_only=True,
#         verbose=1
#     )
# ]

# # === Training Phase 1 ===
# print("\n[6/6] Starting training...")
# print("\n" + "="*70)
# print("PHASE 1: Initial Training")
# print("="*70)

# history = model.fit(
#     train_ds,
#     validation_data=val_ds,
#     epochs=EPOCHS,
#     callbacks=callbacks,
#     verbose=1
# )

# # === Training Phase 2: Fine-tuning (Transfer Learning Only) ===
# if use_transfer:
#     print("\n" + "="*70)
#     print("PHASE 2: Fine-tuning (Unfreezing base model)")
#     print("="*70)
    
#     # Unfreeze base model
#     base_model.trainable = True
    
#     # Freeze first 100 layers, fine-tune the rest
#     for layer in base_model.layers[:100]:
#         layer.trainable = False
    
#     # Recompile with lower learning rate
#     model.compile(
#         optimizer=keras.optimizers.Adam(learning_rate=1e-5),
#         loss='categorical_crossentropy',
#         metrics=['accuracy', keras.metrics.TopKCategoricalAccuracy(k=3, name='top_3_accuracy')]
#     )
    
#     print(f"\nTrainable layers: {sum([1 for layer in model.layers if layer.trainable])}")
    
#     # Continue training
#     history_finetune = model.fit(
#         train_ds,
#         validation_data=val_ds,
#         epochs=20,
#         initial_epoch=len(history.history['loss']),
#         callbacks=callbacks,
#         verbose=1
#     )

# # === Evaluation ===
# print("\n" + "="*70)
# print("FINAL EVALUATION ON TEST SET")
# print("="*70)

# test_loss, test_acc, test_top3 = model.evaluate(test_ds, verbose=1)
# print(f"\nTest Accuracy: {test_acc:.4f}")
# print(f"Test Top-3 Accuracy: {test_top3:.4f}")
# print(f"Test Loss: {test_loss:.4f}")

# # === Save Model ===
# model.save("tea_leaf_model_improved.h5")
# print("\n✓ Model saved as: tea_leaf_model_improved.h5")

# # === Plot Training History ===
# print("\n[7/7] Generating training plots...")

# fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# # Accuracy
# axes[0].plot(history.history['accuracy'], label='Train Accuracy')
# axes[0].plot(history.history['val_accuracy'], label='Val Accuracy')
# axes[0].set_xlabel('Epoch')
# axes[0].set_ylabel('Accuracy')
# axes[0].set_title('Model Accuracy')
# axes[0].legend()
# axes[0].grid(True, alpha=0.3)

# # Loss
# axes[1].plot(history.history['loss'], label='Train Loss')
# axes[1].plot(history.history['val_loss'], label='Val Loss')
# axes[1].set_xlabel('Epoch')
# axes[1].set_ylabel('Loss')
# axes[1].set_title('Model Loss')
# axes[1].legend()
# axes[1].grid(True, alpha=0.3)

# plt.tight_layout()
# plt.savefig('training_history_improved.png', dpi=150)
# print("✓ Training plots saved as: training_history_improved.png")
# plt.show()

# print("\n" + "="*70)
# print("TRAINING COMPLETE!")
# print("="*70)
# print("\nNext steps:")
# print("1. Run gradcam_diagnostics.py again to check improvements")
# print("2. Update MODEL_PATH in grad_cam.py to 'tea_leaf_model_improved.h5'")
# print("3. Compare new Grad-CAM visualizations")





































# # Improved Training Script for Tea Leaf Disease Classification
# import tensorflow as tf
# from tensorflow import keras
# from tensorflow.keras import layers, models
# from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
# import matplotlib.pyplot as plt
# import numpy as np
# import os

# # === Directories ===
# BASE_DIR = r"D:\Research\4 Preprocessed\Leaf_Disease_Dataset5"
# TRAIN_DIR = os.path.join(BASE_DIR, "Train")
# VAL_DIR = os.path.join(BASE_DIR, "Validation")
# TEST_DIR = os.path.join(BASE_DIR, "Test")

# # === Constants ===
# IMG_SIZE = (224, 224)  # Reduced for better memory usage
# BATCH_SIZE = 32
# SEED = 42
# EPOCHS = 30

# print("="*70)
# print("IMPROVED TEA LEAF DISEASE CLASSIFICATION MODEL")
# print("="*70)

# # === Load Datasets ===
# print("\n[1/6] Loading datasets...")
# train_ds = tf.keras.preprocessing.image_dataset_from_directory(
#     TRAIN_DIR,
#     seed=SEED,
#     image_size=IMG_SIZE,
#     batch_size=BATCH_SIZE,
#     label_mode='categorical'  # Changed for better loss computation
# )

# val_ds = tf.keras.preprocessing.image_dataset_from_directory(
#     VAL_DIR,
#     seed=SEED,
#     image_size=IMG_SIZE,
#     batch_size=BATCH_SIZE,
#     label_mode='categorical'
# )

# test_ds = tf.keras.preprocessing.image_dataset_from_directory(
#     TEST_DIR,
#     seed=SEED,
#     image_size=IMG_SIZE,
#     batch_size=BATCH_SIZE,
#     label_mode='categorical'
# )

# class_names = train_ds.class_names
# num_classes = len(class_names)
# print(f"Classes detected: {class_names}")
# print(f"Number of classes: {num_classes}")

# # === Normalize Images ===
# print("\n[2/6] Normalizing images...")
# normalization_layer = layers.Rescaling(1./255)

# train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
# val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))
# test_ds = test_ds.map(lambda x, y: (normalization_layer(x), y))

# # Prefetch for performance
# AUTOTUNE = tf.data.AUTOTUNE
# train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
# val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
# test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)

# # === Enhanced Data Augmentation ===
# print("\n[3/6] Setting up data augmentation...")
# data_augmentation = keras.Sequential([
#     layers.RandomFlip("horizontal_and_vertical"),
#     layers.RandomRotation(0.3),
#     layers.RandomZoom(0.2),
#     layers.RandomContrast(0.2),
#     layers.RandomBrightness(0.2),
# ], name="data_augmentation")

# # === OPTION 1: Improved Custom CNN ===
# def create_improved_cnn():
#     """Deeper CNN with better feature extraction."""
#     model = models.Sequential([
#         layers.Input(shape=(224, 224, 3)),
#         data_augmentation,

#         # Block 1
#         layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
#         layers.BatchNormalization(),
#         layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
#         layers.BatchNormalization(),
#         layers.MaxPooling2D(2, 2),
#         layers.Dropout(0.25),

#         # Block 2
#         layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
#         layers.BatchNormalization(),
#         layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
#         layers.BatchNormalization(),
#         layers.MaxPooling2D(2, 2),
#         layers.Dropout(0.25),

#         # Block 3
#         layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
#         layers.BatchNormalization(),
#         layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
#         layers.BatchNormalization(),
#         layers.MaxPooling2D(2, 2),
#         layers.Dropout(0.25),

#         # Block 4
#         layers.Conv2D(512, (3, 3), activation='relu', padding='same'),
#         layers.BatchNormalization(),
#         layers.Conv2D(512, (3, 3), activation='relu', padding='same'),
#         layers.BatchNormalization(),
#         layers.MaxPooling2D(2, 2),
#         layers.Dropout(0.25),

#         # Classification head
#         layers.GlobalAveragePooling2D(),
#         layers.Dense(512, activation='relu'),
#         layers.BatchNormalization(),
#         layers.Dropout(0.5),
#         layers.Dense(256, activation='relu'),
#         layers.BatchNormalization(),
#         layers.Dropout(0.4),
#         layers.Dense(num_classes, activation='softmax')
#     ], name="improved_cnn")
    
#     return model


# # === OPTION 2: Transfer Learning (RECOMMENDED) ===
# def create_transfer_learning_model():
#     """Using pretrained EfficientNetB0 for better feature extraction."""
#     # Load pretrained base
#     base_model = tf.keras.applications.EfficientNetB0(
#         include_top=False,
#         weights='imagenet',
#         input_shape=(224, 224, 3),
#         drop_connect_rate=0.2
#     )
    
#     # Freeze base model initially
#     base_model.trainable = False
    
#     model = models.Sequential([
#         layers.Input(shape=(224, 224, 3)),
#         data_augmentation,
#         base_model,
#         layers.GlobalAveragePooling2D(),
#         layers.BatchNormalization(),
#         layers.Dense(512, activation='relu'),
#         layers.Dropout(0.5),
#         layers.Dense(256, activation='relu'),
#         layers.Dropout(0.3),
#         layers.Dense(num_classes, activation='softmax')
#     ], name="efficientnet_transfer")
    
#     return model, base_model


# # === Choose Model ===
# print("\n[4/6] Building model...")
# print("\nSelect model architecture:")
# print("1. Improved Custom CNN (trains from scratch)")
# print("2. Transfer Learning with EfficientNetB0 (RECOMMENDED)")

# model_choice = input("Enter choice (1 or 2, default=2): ").strip() or "2"

# if model_choice == "1":
#     print("\nBuilding Improved Custom CNN...")
#     model = create_improved_cnn()
#     use_transfer = False
# else:
#     print("\nBuilding Transfer Learning Model...")
#     model, base_model = create_transfer_learning_model()
#     use_transfer = True

# # === Compile Model ===
# print("\n[5/6] Compiling model...")
# initial_learning_rate = 0.001 if model_choice == "1" else 0.0001

# model.compile(
#     optimizer=keras.optimizers.Adam(learning_rate=initial_learning_rate),
#     loss='categorical_crossentropy',
#     metrics=['accuracy', keras.metrics.TopKCategoricalAccuracy(k=3, name='top_3_accuracy')]
# )

# model.summary()

# # === Callbacks ===
# callbacks = [
#     EarlyStopping(
#         monitor='val_loss',
#         patience=10,
#         restore_best_weights=True,
#         verbose=1
#     ),
#     ReduceLROnPlateau(
#         monitor='val_loss',
#         factor=0.5,
#         patience=5,
#         min_lr=1e-7,
#         verbose=1
#     ),
#     ModelCheckpoint(
#         'best_tea_leaf_model.h5',
#         monitor='val_accuracy',
#         save_best_only=True,
#         verbose=1
#     )
# ]

# # === Training Phase 1 ===
# print("\n[6/6] Starting training...")
# print("\n" + "="*70)
# print("PHASE 1: Initial Training")
# print("="*70)

# history = model.fit(
#     train_ds,
#     validation_data=val_ds,
#     epochs=EPOCHS,
#     callbacks=callbacks,
#     verbose=1
# )

# # === Training Phase 2: Fine-tuning (Transfer Learning Only) ===
# if use_transfer:
#     print("\n" + "="*70)
#     print("PHASE 2: Fine-tuning (Unfreezing base model)")
#     print("="*70)
    
#     # Unfreeze base model
#     base_model.trainable = True
    
#     # Freeze first 100 layers, fine-tune the rest
#     for layer in base_model.layers[:100]:
#         layer.trainable = False
    
#     # Recompile with lower learning rate
#     model.compile(
#         optimizer=keras.optimizers.Adam(learning_rate=1e-5),
#         loss='categorical_crossentropy',
#         metrics=['accuracy', keras.metrics.TopKCategoricalAccuracy(k=3, name='top_3_accuracy')]
#     )
    
#     print(f"\nTrainable layers: {sum([1 for layer in model.layers if layer.trainable])}")
    
#     # Continue training
#     history_finetune = model.fit(
#         train_ds,
#         validation_data=val_ds,
#         epochs=20,
#         initial_epoch=len(history.history['loss']),
#         callbacks=callbacks,
#         verbose=1
#     )

# # === Evaluation ===
# print("\n" + "="*70)
# print("FINAL EVALUATION ON TEST SET")
# print("="*70)

# test_loss, test_acc, test_top3 = model.evaluate(test_ds, verbose=1)
# print(f"\nTest Accuracy: {test_acc:.4f}")
# print(f"Test Top-3 Accuracy: {test_top3:.4f}")
# print(f"Test Loss: {test_loss:.4f}")

# # === Save Model ===
# model.save("tea_leaf_model_improved.h5")
# print("\n✓ Model saved as: tea_leaf_model_improved.h5")

# # === Plot Training History ===
# print("\n[7/7] Generating training plots...")

# fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# # Accuracy
# axes[0].plot(history.history['accuracy'], label='Train Accuracy')
# axes[0].plot(history.history['val_accuracy'], label='Val Accuracy')
# axes[0].set_xlabel('Epoch')
# axes[0].set_ylabel('Accuracy')
# axes[0].set_title('Model Accuracy')
# axes[0].legend()
# axes[0].grid(True, alpha=0.3)

# # Loss
# axes[1].plot(history.history['loss'], label='Train Loss')
# axes[1].plot(history.history['val_loss'], label='Val Loss')
# axes[1].set_xlabel('Epoch')
# axes[1].set_ylabel('Loss')
# axes[1].set_title('Model Loss')
# axes[1].legend()
# axes[1].grid(True, alpha=0.3)

# plt.tight_layout()
# plt.savefig('training_history_improved.png', dpi=150)
# print("✓ Training plots saved as: training_history_improved.png")
# plt.show()

# print("\n" + "="*70)
# print("TRAINING COMPLETE!")
# print("="*70)
# print("\nNext steps:")
# print("1. Run gradcam_diagnostics.py again to check improvements")
# print("2. Update MODEL_PATH in grad_cam.py to 'tea_leaf_model_improved.h5'")
# print("3. Compare new Grad-CAM visualizations")
