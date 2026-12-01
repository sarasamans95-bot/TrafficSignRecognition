
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="Traffic Sign Recognition",
    page_icon="🚦",
    layout="centered"
)

# Traffic sign class names
CLASS_NAMES = [
    "Speed Limit 20 km/h",
    "Speed Limit 30 km/h",
    "Speed Limit 50 km/h",
    "Speed Limit 60 km/h",
    "Speed Limit 70 km/h",
    "Speed Limit 80 km/h",
    "End of Speed Limit 80 km/h",
    "Speed Limit 100 km/h",
    "Speed Limit 120 km/h",
    "No Passing",
    "No Passing for Trucks",
    "Road Intersection Warning",
    "Priority Road",
    "Yield",
    "Stop",
    "No Vehicles",
    "No Trucks",
    "No Entry",
    "General Caution",
    "Dangerous Left Curve",
    "Dangerous Right Curve",
    "Double Curve",
    "Bumpy Road",
    "Slippery Road",
    "Road Narrows",
    "Road Work",
    "Traffic Signals Ahead",
    "Pedestrians",
    "Children Crossing",
    "Bicycle Crossing",
    "Beware of Ice",
    "Wild Animals Crossing",
    "End of Speed Limit",
    "Turn Right",
    "Turn Left",
    "Go Straight",
    "Go Straight or Right",
    "Go Straight or Left",
    "Keep Right",
    "Keep Left",
    "Roundabout",
    "End of No Passing",
    "End of No Passing for Trucks"
]

# Load trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("traffic_sign_cnn.keras")

model = load_model()

# Application heading
st.title("🚦 Traffic Sign Recognition System")

st.write(
    "Upload a traffic sign image and let our CNN model "
    "identify the traffic sign."
)

st.divider()

# Upload image
uploaded_file = st.file_uploader(
    "Choose a traffic sign image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Traffic Sign", width=300)

    if st.button("Recognize Traffic Sign"):

        # Preprocess image exactly like training
        processed_image = image.resize((32, 32))

        image_array = np.array(processed_image)
        image_array = image_array.astype("float32") / 255.0
        image_array = np.expand_dims(image_array, axis=0)

        # Make prediction
        predictions = model.predict(image_array)

        predicted_class = int(np.argmax(predictions[0]))
        confidence = float(np.max(predictions[0])) * 100

        # Display result
        st.success("Traffic Sign Recognized!")

        st.subheader("Prediction")
        st.write(CLASS_NAMES[predicted_class])

        st.metric("Confidence", f"{confidence:.2f}%")

        st.subheader("Top 3 Predictions")

        top_indices = np.argsort(predictions[0])[-3:][::-1]

        for index in top_indices:
            st.write(
                f"{CLASS_NAMES[index]}: "
                f"{predictions[0][index] * 100:.2f}%"
            )

st.divider()

st.caption("AI-Based Traffic Sign Recognition using CNN")
