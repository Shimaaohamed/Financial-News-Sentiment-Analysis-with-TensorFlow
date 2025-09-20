import tensorflow as tf
import tensorflow_hub as hub
import tensorflow_text as text
from preprocessing import load_dataset, prepare_text_dataset

def build_model():
    # باستخدام BERT من TensorFlow Hub
    encoder_url = "https://tfhub.dev/google/nnlm-en-dim50/2"
    hub_layer = hub.KerasLayer(encoder_url, input_shape=[], dtype=tf.string, trainable=True)

    model = tf.keras.Sequential([
        hub_layer,
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model

def train_model():
    train_data, val_data, test_data = load_dataset("imdb_reviews")
    train_ds = prepare_text_dataset(train_data)
    val_ds = prepare_text_dataset(val_data)

    model = build_model()
    history = model.fit(train_ds, epochs=5, validation_data=val_ds)

    model.save("sentiment_model.h5")
    print("✅ Model saved as sentiment_model.h5")

if __name__ == "__main__":
    train_model()
