"""Streamlit interface. Run with:  streamlit run app.py"""
import cv2
import streamlit as st

import face_engine as engine

st.set_page_config(page_title="Face Recognition & Expression Detection")
st.title("Face Recognition & Expression Detection")
st.caption("Expression results are estimates of how a face looks, "
           "not proof of how someone feels.")
TYPES = ["jpg", "jpeg", "png"]
analyse_tab, register_tab = st.tabs(["Analyse", "Register"])

with register_tab:
    name = st.text_input("Person's name")
    files = st.file_uploader("Clear photos of this person only", TYPES,
                             accept_multiple_files=True)
    consent = st.checkbox("This person has consented to being registered.")
    if st.button("Register", disabled=not (name and files and consent)):
        for file in files:
            try:
                engine.register(name, engine.read_image(file.getvalue()))
                st.success(f"{file.name}: registered")
            except ValueError as error:
                st.error(f"{file.name}: {error}")

    registry = engine.load_registry()
    if registry:
        st.write("Registered:", ", ".join(registry))
        person = st.selectbox("Remove a person", list(registry))
        if st.button("Delete"):
            del registry[person]
            engine.save_registry(registry)
            st.rerun()

with analyse_tab:
    threshold = st.slider("Recognition threshold (lower = stricter)",
                          0.10, 0.60, engine.THRESHOLD, 0.01)
    file = st.file_uploader("Image to analyse", TYPES, key="analyse")
    if file:
        try:
            with st.spinner("Analysing (the first run downloads models)..."):
                image = engine.read_image(file.getvalue())
                output, results = engine.analyse(image, threshold)
        except ValueError as error:
            st.error(str(error))
        else:
            st.image(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
            if results:
                st.dataframe(results, hide_index=True)
            else:
                st.warning("No face detected.")
