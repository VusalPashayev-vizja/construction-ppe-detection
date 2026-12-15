import streamlit as st
from ultralytics import YOLO
from PIL import Image
import tempfile
import os

st.set_page_config(
    page_title="Construction PPE Detection",
    page_icon="👷",
    layout="wide"
)

st.title("🏗️ Construction PPE Detection")
st.write(
    "Upload a construction site image to detect workers "
    "and Personal Protective Equipment (PPE)."
)

@st.cache_resource
def load_model():
    return YOLO("best.pt")

try:
    model = load_model()
    st.success("YOLO11n model loaded successfully!")
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

confidence = st.slider(
    "Confidence Threshold",
    min_value=0.1,
    max_value=0.9,
    value=0.25,
    step=0.05
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Detect PPE"):
        with st.spinner("Detecting objects..."):
            with tempfile.NamedTemporaryFile(
                suffix=".jpg", delete=False
            ) as temp:
                image.save(temp.name)
                temp_path = temp.name

            try:
                results = model.predict(
                    source=temp_path,
                    conf=confidence,
                    imgsz=640
                )

                annotated = results[0].plot()
                annotated = annotated[:, :, ::-1]

                st.subheader("Detection Results")
                st.image(
                    annotated,
                    caption="Detected PPE and Workers",
                    use_container_width=True
                )

                if len(results[0].boxes) > 0:
                    st.subheader("Detected Classes")

                    for box in results[0].boxes:
                        class_id = int(box.cls[0])
                        class_name = model.names[class_id]
                        score = float(box.conf[0])

                        st.write(
                            f"- **{class_name}** "
                            f"(Confidence: {score:.2%})"
                        )
                else:
                    st.warning("No objects detected.")

            finally:
                os.remove(temp_path)
