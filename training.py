
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# 1. Project settings
IMG_SIZE = 96
BATCH_SIZE = 32
EPOCHS = 5
MODEL_PATH = "cifar10_model.keras"

# 2. Load CIFAR-10 dataset
(x_train, y_train), (x_test, y_test) = (
    tf.keras.datasets.cifar10.load_data()
)

# Use a smaller subset to reduce training time
x_train = x_train[:10000]
y_train = y_train[:10000]
x_test = x_test[:2000]
y_test = y_test[:2000]

print("Training images:", x_train.shape)
print("Testing images:", x_test.shape)

# 3. Data augmentation
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1)
])

# 4. Preprocess images
def preprocess(image, label):
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = tf.cast(image, tf.float32)
    return image, tf.cast(tf.squeeze(label), tf.int32)

train_ds = tf.data.Dataset.from_tensor_slices(
    (x_train, y_train)
)

train_ds = (
    train_ds
    .shuffle(5000)
    .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

test_ds = tf.data.Dataset.from_tensor_slices(
    (x_test, y_test)
)

test_ds = (
    test_ds
    .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

# 5. Load pretrained MobileNetV2
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

# 6. Build classification model
inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

x = data_augmentation(inputs)
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.2)(x)

outputs = tf.keras.layers.Dense(
    10,
    activation="softmax"
)(x)

model = tf.keras.Model(inputs, outputs)

# 7. Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# 8. Train model
history = model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=EPOCHS
)

# 9. Evaluate model
loss, accuracy = model.evaluate(test_ds)

print("\nMODEL EVALUATION")
print("-------------------------")
print("Test Loss:", loss)
print("Test Accuracy:", accuracy)

# 10. Predictions
y_true = y_test.flatten()
predictions = model.predict(test_ds)
y_pred = np.argmax(predictions, axis=1)

print("\nCLASSIFICATION METRICS")
print("-------------------------")
print("Accuracy:", accuracy_score(y_true, y_pred))
print("Precision:", precision_score(
    y_true, y_pred, average="weighted", zero_division=0
))
print("Recall:", recall_score(
    y_true, y_pred, average="weighted", zero_division=0
))
print("F1 Score:", f1_score(
    y_true, y_pred, average="weighted", zero_division=0
))

# 11. Plot training curves
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.savefig("training_curves.png")
plt.show()

# 12. Confusion matrix
class_names = [
    "Airplane", "Automobile", "Bird", "Cat", "Deer",
    "Dog", "Frog", "Horse", "Ship", "Truck"
]

cm = confusion_matrix(y_true, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(xticks_rotation=45)
plt.title("CIFAR-10 Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

# 13. Save trained model
model.save(MODEL_PATH)

print("\nModel saved successfully:", MODEL_PATH)

# 14. Sample inference
sample_image = x_test[0]

image = tf.image.resize(
    sample_image, (IMG_SIZE, IMG_SIZE)
)

image = tf.expand_dims(image, axis=0)

result = model.predict(image)
predicted_class = np.argmax(result[0])

print("\nSAMPLE INFERENCE")
print("Predicted class:", class_names[predicted_class])
print("Actual class:", class_names[int(y_test[0][0])])

