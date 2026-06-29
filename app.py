import streamlit as st
import tensorflow as tf
import numpy as np


# Load trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model.h5")


model = load_model()


# Title
st.title("MNIST Digit Classifier")
st.write("Upload a digit image and the neural network will predict it.")


# File uploader
uploaded_file = st.file_uploader(
    "Upload a digit image",
    type=["png", "jpg", "jpeg"]
)


if uploaded_file is not None:

    # Display uploaded image
    st.image(
        uploaded_file,
        caption="Uploaded Image",
        width=200
    )


    # Convert image to 28x28 grayscale
    image = tf.keras.utils.load_img(
        uploaded_file,
        target_size=(28, 28),
        color_mode="grayscale"
    )


    # Convert image to numpy array
    image_array = tf.keras.utils.img_to_array(image)


    # Normalize pixels
    image_array = image_array / 255.0


    # Add batch dimension
    image_array = np.expand_dims(
        image_array,
        axis=0
    )


    # Prediction
    prediction = model.predict(image_array)


    # Get predicted digit
    digit = np.argmax(prediction)


    # Confidence
    confidence = np.max(prediction) * 100


    st.success(f"Predicted Digit: {digit}")

    st.write(
        f"Confidence: {confidence:.2f}%"
    )