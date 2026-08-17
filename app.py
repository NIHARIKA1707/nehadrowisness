```python
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="DriveGuard AI",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = Path(__file__).parent / "EfficientNet_B0.keras"

IMG_SIZE = (224, 224)

# IMPORTANT:
# Keep this order exactly the same as the order used
# when your model was trained.
CLASS_NAMES = [
    "Closed",
    "Open",
    "no_yawn",
    "yawn"
]


# ============================================================
# PROFESSIONAL CSS
# ============================================================

st.markdown(
    """
    <style>

    .block-container {
        max-width: 1250px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .main-title {
        text-align: center;
        font-size: 2.4rem;
        font-weight: 800;
        margin-bottom: 8px;
    }

    .subtitle {
        text-align: center;
        color: #64748b;
        font-size: 1.05rem;
        margin-bottom: 30px;
    }

    .section-card {
        padding: 25px;
        border-radius: 20px;
        border: 1px solid #dbe3ec;
        margin-top: 20px;
        margin-bottom: 20px;
    }

    .small-title {
        font-size: 1.15rem;
        font-weight: 700;
    }

    .footer {
        text-align: center;
        color: #64748b;
        padding: 30px 10px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource(show_spinner="Loading EfficientNet-B0...")
def load_model():

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


model = None
model_error = None

if MODEL_PATH.exists():

    try:
        model = load_model()

    except Exception as e:

        model_error = str(e)


# ============================================================
# MAIN TITLE
# ============================================================

st.markdown(
    """
    <div class="main-title">
        🚗 AI Agent for Driver Drowsiness Detection and
        Intelligent Road Safety Assistance using EfficientNet-B0
    </div>

    <div class="subtitle">
        DriveGuard AI • Intelligent Driver Safety Analytics
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# MODEL STATUS
# ============================================================

if model is None:

    st.error(
        "⚠️ EfficientNet_B0.keras could not be loaded."
    )

    st.info(
        "Make sure EfficientNet_B0.keras is uploaded "
        "to the same GitHub repository folder as app.py."
    )

    if model_error:

        with st.expander("Technical error"):

            st.code(model_error)


# ============================================================
# PROJECT OVERVIEW
# ============================================================

st.markdown(
    '<div class="section-card">',
    unsafe_allow_html=True
)

st.header("🎯 Project Overview")

st.write(
    "This project presents an AI-powered driver monitoring "
    "system designed to identify visual signs associated "
    "with driver drowsiness and provide intelligent road "
    "safety assistance."
)

st.write(
    "The system uses EfficientNet-B0 to classify driver "
    "images into four trained categories: Closed, Open, "
    "no_yawn and yawn."
)

st.markdown(
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# DROWSINESS DETECTION
# ============================================================

st.markdown(
    '<div class="section-card">',
    unsafe_allow_html=True
)

st.header("🔍 Driver Drowsiness Detection")

st.write(
    "Upload a clear driver image or use the camera. "
    "The image is processed by the trained EfficientNet-B0 model."
)


if model is not None:

    input_col, result_col = st.columns(
        [1, 1],
        gap="large"
    )


    # --------------------------------------------------------
    # INPUT
    # --------------------------------------------------------

    with input_col:

        st.subheader("📷 Image Input")

        input_method = st.radio(
            "Choose input method",
            [
                "📁 Upload Image",
                "📷 Camera"
            ],
            horizontal=True
        )

        image = None


        if input_method == "📁 Upload Image":

            uploaded_file = st.file_uploader(
                "Upload JPG, JPEG or PNG",
                type=[
                    "jpg",
                    "jpeg",
                    "png"
                ]
            )

            if uploaded_file is not None:

                image = Image.open(
                    uploaded_file
                ).convert("RGB")


        else:

            camera_file = st.camera_input(
                "Take a driver image"
            )

            if camera_file is not None:

                image = Image.open(
                    camera_file
                ).convert("RGB")


        if image is not None:

            st.image(
                image,
                caption="Input Image",
                use_container_width=True
            )

        else:

            st.info(
                "Upload an image or use the camera "
                "to start detection."
            )


    # --------------------------------------------------------
    # RESULT
    # --------------------------------------------------------

    with result_col:

        st.subheader("🧠 AI Detection Result")


        if image is not None:

            # ----------------------------------------------
            # PREPROCESSING
            # ----------------------------------------------

            resized_image = image.resize(
                IMG_SIZE
            )

            image_array = np.asarray(
                resized_image,
                dtype=np.float32
            )

            image_array = np.expand_dims(
                image_array,
                axis=0
            )


            # ----------------------------------------------
            # PREDICTION
            # ----------------------------------------------

            try:

                probabilities = model.predict(
                    image_array,
                    verbose=0
                )[0]


                prediction_index = int(
                    np.argmax(probabilities)
                )


                prediction = CLASS_NAMES[
                    prediction_index
                ]


                confidence = float(
                    probabilities[
                        prediction_index
                    ]
                )


                # ------------------------------------------
                # RESULT MESSAGE
                # ------------------------------------------

                if confidence < 0.60:

                    st.warning(
                        "⚠️ Low-confidence prediction"
                    )

                    st.write(
                        "The model is not sufficiently "
                        "confident about this image. "
                        "Try a clearer driver image."
                    )


                elif prediction in [
                    "Closed",
                    "yawn"
                ]:

                    st.error(
                        f"⚠️ Possible drowsiness detected: "
                        f"{prediction}"
                    )

                    st.warning(
                        "For safety, if the driver feels "
                        "tired, stop at a safe location "
                        "and take a break."
                    )


                else:

                    st.success(
                        f"✅ Detected state: {prediction}"
                    )


                # ------------------------------------------
                # METRICS
                # ------------------------------------------

                metric1, metric2 = st.columns(2)

                metric1.metric(
                    "Prediction",
                    prediction
                )

                metric2.metric(
                    "Confidence",
                    f"{confidence * 100:.2f}%"
                )


                # ------------------------------------------
                # PROBABILITIES
                # ------------------------------------------

                st.subheader(
                    "📊 Prediction Probabilities"
                )

                probability_results = sorted(
                    zip(
                        CLASS_NAMES,
                        probabilities
                    ),
                    key=lambda item: item[1],
                    reverse=True
                )


                for class_name, probability in \
                        probability_results:

                    st.write(
                        f"**{class_name}** — "
                        f"{probability * 100:.2f}%"
                    )

                    st.progress(
                        float(probability)
                    )


            except Exception as e:

                st.error(
                    "Prediction failed."
                )

                st.code(
                    str(e)
                )


st.markdown(
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# TRAFFIC & ROAD IMAGE INFORMATION
# ============================================================

st.markdown(
    '<div class="section-card">',
    unsafe_allow_html=True
)

st.header("🚦 Traffic & Road Safety Assistance")

st.write(
    "The current EfficientNet-B0 model is trained specifically "
    "for drowsiness-related classes. It is not a traffic-sign "
    "or traffic-light recognition model."
)

st.info(
    "💡 Traffic signals, road signs and vehicles should not "
    "be classified using the current four-class drowsiness model."
)

st.write(
    "**Current supported classes:** "
    "Closed • Open • no_yawn • yawn"
)

st.write(
    "A dedicated traffic-signal model can be integrated later "
    "for Red / Yellow / Green and road-sign recognition."
)

st.markdown(
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# INTELLIGENT ROAD SAFETY ASSISTANCE
# ============================================================

st.markdown(
    '<div class="section-card">',
    unsafe_allow_html=True
)

st.header("🛡️ Intelligent Road Safety Assistance")


safety_col1, safety_col2, safety_col3 = st.columns(3)


with safety_col1:

    st.info(
        "👁️ **Drowsiness Monitoring**\n\n"
        "Analyzes visual patterns associated "
        "with the trained drowsiness classes."
    )


with safety_col2:

    st.warning(
        "⚠️ **Drowsiness Alert**\n\n"
        "Possible drowsiness states are highlighted "
        "with an on-screen safety warning."
    )


with safety_col3:

    st.success(
        "🛑 **Safety Recommendation**\n\n"
        "If tired, the driver should stop at a "
        "safe location and take a break."
    )


st.markdown(
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# MODEL PERFORMANCE COMPARISON
# ============================================================

st.markdown(
    '<div class="section-card">',
    unsafe_allow_html=True
)

st.header("📊 Model Performance Comparison")

st.write(
    "Previously reported evaluation results:"
)


performance1, performance2, performance3 = \
    st.columns(3)


with performance1:

    st.metric(
        "CNN",
        "72.29%"
    )


with performance2:

    st.metric(
        "MobileNetV3-Small",
        "84.53%"
    )


with performance3:

    st.metric(
        "🏆 EfficientNet-B0",
        "90.53%"
    )


st.subheader("Performance Metrics")


performance_table = {

    "Model": [
        "CNN",
        "MobileNetV3-Small",
        "EfficientNet-B0"
    ],

    "Accuracy": [
        "72.29%",
        "84.53%",
        "90.53%"
    ],

    "Precision": [
        "72.86%",
        "85.79%",
        "91.19%"
    ],

    "Recall": [
        "72.29%",
        "84.53%",
        "90.53%"
    ],

    "F1-Score": [
        "72.11%",
        "84.15%",
        "90.44%"
    ]
}


st.table(
    performance_table
)


st.subheader("📈 Accuracy Comparison")


st.bar_chart(
    {
        "CNN": 72.29,
        "MobileNetV3-Small": 84.53,
        "EfficientNet-B0": 90.53
    }
)


st.success(
    "🏆 EfficientNet-B0 currently has the highest "
    "reported accuracy: 90.53%."
)

st.markdown(
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# PROJECT SUMMARY
# ============================================================

st.markdown(
    '<div class="section-card">',
    unsafe_allow_html=True
)

st.header("📘 Project Summary")


summary1, summary2, summary3, summary4 = \
    st.columns(4)


summary1.metric(
    "Model",
    "EfficientNet-B0"
)

summary2.metric(
    "Reported Accuracy",
    "90.53%"
)

summary3.metric(
    "Classes",
    "4"
)

summary4.metric(
    "System Status",
    "Online" if model is not None else "Offline"
)


st.write(
    "**Recognized Classes:** "
    "Closed • Open • no_yawn • yawn"
)

st.write(
    "**System Flow:** "
    "Image / Camera → Preprocessing → "
    "EfficientNet-B0 → Prediction → "
    "Confidence → Safety Assistance"
)


st.markdown(
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# DISCLAIMER
# ============================================================

st.caption(
    "⚠️ This is an AI-assisted academic project. "
    "It should not be considered a certified vehicle "
    "safety, medical or emergency system."
)


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">

        <b>DriveGuard AI</b><br>

        AI Agent for Driver Drowsiness Detection and
        Intelligent Road Safety Assistance using EfficientNet-B0

    </div>
    """,
    unsafe_allow_html=True
)
```
