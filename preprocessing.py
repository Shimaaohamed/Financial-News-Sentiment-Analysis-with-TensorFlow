import tensorflow_datasets as tfds
import tensorflow as tf

def load_dataset(name="imdb_reviews", split_ratio=0.8):
    dataset, info = tfds.load(name, with_info=True, as_supervised=True)

    train_size = int(info.splits['train'].num_examples * split_ratio)

    train_data = dataset['train'].take(train_size)
    val_data = dataset['train'].skip(train_size)
    test_data = dataset['test']

    return train_data, val_data, test_data

def prepare_text_dataset(ds, batch_size=32, buffer_size=10000):
    return ds.shuffle(buffer_size).batch(batch_size).prefetch(tf.data.AUTOTUNE)
