import tensorflow as tf
from preprocessing import load_dataset, prepare_text_dataset

def evaluate_model():
    _, _, test_data = load_dataset("imdb_reviews")
    test_ds = prepare_text_dataset(test_data)

    model = tf.keras.models.load_model("sentiment_model.h5", compile=False)
    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])

    loss, acc = model.evaluate(test_ds)
    print(f"✅ Test Accuracy: {acc:.4f}")

if __name__ == "__main__":
    evaluate_model()
