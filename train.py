import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# Paths
DATASET_PATH = "dataset/PlantVillage"
MODEL_PATH = "model/potato_model.keras"   # output file that gets created after training
IMG_SIZE = (224, 224)
BATCH_SIZE = 32 #means 32 images processed at once
EPOCHS = 25

os.makedirs("model", exist_ok=True)

print("Folders found in dataset:")
for folder in os.listdir(DATASET_PATH):
    print(" -", folder)

#  augmentation to increase diversity of training data and reduce overfitting
datagen = ImageDataGenerator(#used for augmentation rest rescale etc are hyperparameters
    rescale=1.0 / 255,
    validation_split=0.2,
    horizontal_flip=True,
    zoom_range=0.15,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    brightness_range=[0.7, 1.3],
    fill_mode="nearest"
)
#loading data for training
train_data = datagen.flow_from_directory(#look for images in dataset folder, apply augmentation, and prepare batches for training
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    subset="training",
    class_mode="categorical"
)
#loading data for validation
val_data = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    subset="validation",
    class_mode="categorical"
)

print("Classes found:", train_data.class_indices)
num_classes = len(train_data.class_indices)

if num_classes != 3:# we expect 3 classes: Early Blight, Late Blight, Healthy
    print("\nERROR: Expected 3 classes but found", num_classes)
    exit()

# Base model
base_model = MobileNetV2(#pre-trained model that serves as feature extractor
    input_shape=(224, 224, 3),
    include_top=False,#dont classify in 1000 classes of imagenet, we will add our own classification layers(3)
    weights="imagenet"#preserve learned features from ImageNet dataset, which can help with our potato disease classification task
)

# Freeze more layers to avoid overfitting
base_model.trainable = True
for layer in base_model.layers[:-100]:#freeze all except last 100
    layer.trainable = False

# Model architecture (reduced overconfidence)
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),# compress feature maps to 1D
    layers.BatchNormalization(), # normalize activations to improve training stability
    layers.Dense(128, activation="relu"),# learn complex patterns
    layers.Dropout(0.6),#drops nuerons to prevent overfitting
    layers.Dense(64, activation="relu"),# learn more complex patterns
    layers.Dropout(0.4),#drops nuerons to prevent overfitting
    layers.Dense(3, activation="softmax")# output layer with 3 classes and softmax activation for probabilities
])

# Compile with label smoothing
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.00003),# lower learning rate for fine-tuning(we use bigger learning rate for training from scratch, but when fine-tuning we want to make smaller updates to the weights)
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),# label smoothing to reduce overconfidence
    metrics=["accuracy"]
)

# Early stopping
early_stop = tf.keras.callbacks.EarlyStopping(# stop training if validation loss doesn't improve for 3 epochs
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

print("\nTraining started...\n")

from collections import Counter

# Get class counts
counter = Counter(train_data.classes)
total = sum(counter.values())# total number of samples in training data

class_weights = {}

for i in range(len(counter)):
    class_weights[i] = total / (len(counter) * counter[i])

print("Class Weights:", class_weights)
model.fit(#traing and validation data, with early stopping and class weights to handle imbalance
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=[early_stop],
    class_weight=class_weights
)

# Save model
model.save(MODEL_PATH)
print(f"\nModel saved to {MODEL_PATH}")