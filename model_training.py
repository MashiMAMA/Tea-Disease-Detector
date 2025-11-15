# pyright: reportMissingImports=false
#2

import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import os

# === Directories ===
BASE_DIR = r"D:\Research\4 Preprocessed\Leaf_Disease_Dataset5"
TRAIN_DIR = os.path.join(BASE_DIR, "Train")
VAL_DIR = os.path.join(BASE_DIR, "Validation")
TEST_DIR = os.path.join(BASE_DIR, "Test")

# === Constants ===
IMG_SIZE = (256, 256)
BATCH_SIZE = 32
SEED = 42

# === Load Datasets ===
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    TRAIN_DIR,
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    VAL_DIR,
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

test_ds = tf.keras.preprocessing.image_dataset_from_directory(
    TEST_DIR,
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names
print("Detected Classes:", class_names)

# === Normalize RGB Images ===
def normalize_rgb(image, label):
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

train_ds = train_ds.map(normalize_rgb)
val_ds = val_ds.map(normalize_rgb)
test_ds = test_ds.map(normalize_rgb)

# === Display Sample Images from Train Set ===
plt.figure(figsize=(10, 8))
for images, labels in train_ds.take(1):
    for i in range(9):
        ax = plt.subplot(3, 3, i + 1)
        plt.imshow(images[i].numpy())
        plt.title(class_names[labels[i]])
        plt.axis("off")
plt.tight_layout()
plt.show()

# === Data Augmentation ===
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

# === Define CNN Model ===
model = models.Sequential([
    layers.Input(shape=(256, 256, 3)),
    data_augmentation,

    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2, 2),

    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(len(class_names), activation='softmax')
])

# === Compile Model ===
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# === Callbacks ===
callbacks = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2)
]

# === Train Model ===
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=32,
    callbacks=callbacks
)

# === Evaluate on Test Set ===
test_loss, test_acc = model.evaluate(test_ds)
print(f"Test Accuracy: {test_acc:.4f}")

# === Save Model ===
model.save("tea_leaf_model5.h5")
print("Model saved as tea_leaf_model5.h5")













# # 1
# import tensorflow as tf
# from tensorflow.keras import layers, models
# import matplotlib.pyplot as plt
# import os

# # =========================
# # Paths
# # =========================
# BASE_DIR = r"D:\Research\4 Preprocessed\Leaf_Disease_Dataset5"
# TRAIN_DIR = os.path.join(BASE_DIR, "Train")
# VAL_DIR = os.path.join(BASE_DIR, "Validation")
# TEST_DIR = os.path.join(BASE_DIR, "Test")

# # =========================
# # Constants
# # =========================
# IMG_SIZE = (256, 256)
# BATCH_SIZE = 32

# # =========================
# # Load datasets (No splitting)
# # =========================
# train_ds = tf.keras.preprocessing.image_dataset_from_directory(
#     TRAIN_DIR,
#     image_size=IMG_SIZE,
#     batch_size=BATCH_SIZE,
#     color_mode="rgb"  # still RGB here, we'll convert later
# )

# val_ds = tf.keras.preprocessing.image_dataset_from_directory(
#     VAL_DIR,
#     image_size=IMG_SIZE,
#     batch_size=BATCH_SIZE,
#     color_mode="rgb"
# )

# test_ds = tf.keras.preprocessing.image_dataset_from_directory(
#     TEST_DIR,
#     image_size=IMG_SIZE,
#     batch_size=BATCH_SIZE,
#     color_mode="rgb"
# )

# class_names = train_ds.class_names
# print("Detected Classes:", class_names)

# # =========================
# # Preprocessing: RGB → Grayscale → Normalize
# # =========================
# def to_grayscale_and_normalize(image, label):
#     image = tf.image.rgb_to_grayscale(image)   # (H, W, 1)
#     image = tf.cast(image, tf.float32) / 255.0 # Normalize to [0,1]
#     return image, label

# train_ds = train_ds.map(to_grayscale_and_normalize)
# val_ds = val_ds.map(to_grayscale_and_normalize)
# test_ds = test_ds.map(to_grayscale_and_normalize)

# # =========================
# # Plot sample grayscale images
# # =========================
# plt.figure(figsize=(10, 8))
# for images, labels in train_ds.take(1):
#     for i in range(9):
#         ax = plt.subplot(3, 3, i + 1)
#         plt.imshow(images[i].numpy().squeeze(), cmap='gray')
#         plt.title(class_names[labels[i]])
#         plt.axis("off")
# plt.tight_layout()
# plt.show()

# # =========================
# # Model
# # =========================
# model = models.Sequential([
#     layers.Input(shape=(256, 256, 1)),

#     layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
#     layers.MaxPooling2D(2, 2),

#     layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
#     layers.MaxPooling2D(2, 2),

#     layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
#     layers.MaxPooling2D(2, 2),

#     layers.Flatten(),
#     layers.Dense(128, activation='relu'),
#     layers.Dropout(0.3),
#     layers.Dense(len(class_names), activation='softmax')
# ])

# # =========================
# # Compile & Train
# # =========================
# model.compile(optimizer='adam',
#               loss='sparse_categorical_crossentropy',
#               metrics=['accuracy'])

# model.summary()

# history = model.fit(
#     train_ds,
#     validation_data=val_ds,
#     epochs=32
# )

# # =========================
# # Evaluate on Test set
# # =========================
# test_loss, test_acc = model.evaluate(test_ds)
# print(f"Test Accuracy: {test_acc:.4f}")

