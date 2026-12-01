
import json
import tensorflow as tf
from pathlib import Path

IMG_SIZE = (224, 224)
BATCH = 32
SEED = 42

def get_class_names(path):
    return json.load(open(path))

def make_augmenter():
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.05, seed=SEED),
        tf.keras.layers.RandomZoom(0.1, seed=SEED),
        tf.keras.layers.RandomBrightness(0.1, value_range=(0, 255), seed=SEED),
    ], name="augmentation")

def load_split(root, split, class_names, augment=False, batch=BATCH, shuffle=None):
    """Return a tf.data.Dataset of (image 0-255 float32, one-hot label)."""
    ds = tf.keras.utils.image_dataset_from_directory(
        str(Path(root) / split),
        labels="inferred",
        label_mode="categorical",
        class_names=class_names,
        image_size=IMG_SIZE,
        batch_size=batch,
        shuffle=(augment if shuffle is None else shuffle),
        seed=SEED,
    )
    if augment:
        aug = make_augmenter()
        ds = ds.map(lambda x, y: (aug(x, training=True), y),
                    num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)
