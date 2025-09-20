import streamlit as st
import tensorflow as tf

st.title("📊 Sentiment Analysis (TFDS + TensorFlow Hub)")

model = tf.keras.models.load_model("sentiment_model.h5", compile=False)

user_input = st.text_area("Enter text:")

if st.button("Predict Sentiment"):
    if user_input.strip():
        pred = model.predict([user_input])[0][0]
        label = "Positive 😀" if pred > 0.5 else "Negative 😞"
        st.write(f"Prediction: **{label}** (score={pred:.2f})")
    else:
        st.warning("Please enter some text.")
