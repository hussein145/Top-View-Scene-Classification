import streamlit as st
from PIL import Image

from scripts.predict import available_models, predict
from scripts.compare import compare

st.title("🛰️ Top-View Scene Classifier")

tab_predict, tab_compare = st.tabs(["Predict", "Compare CSVs"])

# ---------------- Predict ----------------
with tab_predict:
    models = available_models()
    if not models:
        st.error("No checkpoints found in outputs/checkpoints/")
    else:
        model_name = st.selectbox("Choose a model", models)
        file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

        if file:
            image = Image.open(file)
            st.image(image, use_container_width=True)
            if st.button("Predict", type="primary"):
                st.success(f"Prediction: **{predict(image, model_name)}**")

# ---------------- Compare ----------------
with tab_compare:
    st.caption("Both CSVs need an `image_id` column and a `label` (or `prediction`) column.")
    col1, col2 = st.columns(2)
    file_a = col1.file_uploader("Reference CSV (true labels / trusted model)", type="csv", key="a")
    file_b = col2.file_uploader("Predictions CSV (to check)", type="csv", key="b")

    if file_a and file_b and st.button("Compare", type="primary"):
        try:
            res = compare(file_a, file_b)
        except ValueError as e:
            st.error(str(e))
        else:
            st.success(f"Accuracy: **{res['accuracy']:.2%}**  ({res['correct']} / {res['total']})")

            if res["only_in_a"] or res["only_in_b"]:
                st.warning(
                    f"{res['only_in_a']} ids only in the reference file, "
                    f"{res['only_in_b']} only in the predictions file (not counted)."
                )

            st.subheader("Accuracy per class")
            st.dataframe(res["per_class"].style.format({"accuracy": "{:.2%}"}))

            st.subheader(f"Mismatches ({len(res['mismatches'])})")
            st.dataframe(res["mismatches"])
            st.download_button(
                "Download mismatches CSV",
                res["mismatches"].to_csv(index=False),
                "mismatches.csv",
            )