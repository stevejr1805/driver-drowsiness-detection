import os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping

# ==============================
# PARAMETERS
# ==============================
# Use forward slashes or raw strings for Windows paths
DATASET_PATH = r"C:\Users\steve\OneDrive\Desktop\dlproject3\dataset"
MODEL_DIR = "models"
MODEL_NAME = "eye_state_cnn.keras"
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_NAME)

IMG_SIZE = 64
BATCH_SIZE = 32
EPOCHS = 15

# ==============================
# DATA AUGMENTATION
# ==============================
datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=15,      # Increased for better real-world robustness
    zoom_range=0.2,
    width_shift_range=0.1,  # Added to help model handle off-center eyes
    height_shift_range=0.1,
    horizontal_flip=True,
    validation_split=0.2
)

train_data = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="training"
)

val_data = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="validation"
)

# ==============================
# CNN MODEL ARCHITECTURE
# ==============================
model = Sequential([
    Conv2D(32, (3, 3), activation="relu", input_shape=(IMG_SIZE, IMG_SIZE, 1)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# ==============================
# TRAIN MODEL
# ==============================
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=[early_stop]
)

# ==============================
# SAVE MODEL
# ==============================
# Create the local 'models' folder if it doesn't exist
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)

model.save(MODEL_PATH)

print(f"✅ Model saved at: {MODEL_PATH}")