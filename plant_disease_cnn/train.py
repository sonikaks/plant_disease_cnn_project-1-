"""Train and evaluate a CNN for plant leaf disease classification."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 15
SEED = 42
DATA_DIR = Path("data/split")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")

def load_datasets():
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "train", image_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        label_mode="int", seed=SEED
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "val", image_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        label_mode="int", shuffle=False
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "test", image_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        label_mode="int", shuffle=False
    )
    class_names = train_ds.class_names
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000, seed=SEED).prefetch(AUTOTUNE)
    val_ds = val_ds.cache().prefetch(AUTOTUNE)
    test_ds = test_ds.cache().prefetch(AUTOTUNE)
    return train_ds, val_ds, test_ds, class_names

def build_model(num_classes):
    model = models.Sequential([
        layers.Input(shape=(128, 128, 3)),
        layers.Rescaling(1.0 / 255),
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.10),
        layers.Conv2D(32, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.40),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def main():
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    train_ds, val_ds, test_ds, class_names = load_datasets()
    model = build_model(len(class_names))
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_DIR / "plant_disease_cnn.keras",
            monitor="val_accuracy", save_best_only=True
        ),
    ]
    history = model.fit(
        train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks
    )

    best_model = tf.keras.models.load_model(
        MODEL_DIR / "plant_disease_cnn.keras"
    )
    test_loss, test_accuracy = best_model.evaluate(test_ds, verbose=1)
    print(f"Test accuracy: {test_accuracy:.4f}")
    print(f"Test loss: {test_loss:.4f}")

    with open(MODEL_DIR / "class_names.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)

    # Save training curves
    plt.figure()
    plt.plot(history.history["accuracy"], label="Training accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("CNN Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "accuracy.png")
    plt.close()

    plt.figure()
    plt.plot(history.history["loss"], label="Training loss")
    plt.plot(history.history["val_loss"], label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("CNN Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "loss.png")
    plt.close()

    with open(REPORT_DIR / "test_metrics.txt", "w") as f:
        f.write(f"Test accuracy: {test_accuracy:.4f}\n")
        f.write(f"Test loss: {test_loss:.4f}\n")
    print("Training complete. Model and reports saved.")

if __name__ == "__main__":
    main()
