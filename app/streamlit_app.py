import streamlit as st

st.set_page_config(
    page_title="AG News Classifier",
    page_icon="📰",
    layout="centered"
)

st.title("AG News Classification")

st.write(
    "Classify news articles into World, Sports, "
    "Business or Sci/Tech."
)

article = st.text_area(
    "Enter your news article",
    height=250
)

uploaded_file = st.file_uploader(
    "Or upload a text file",
    type=["txt"]
)

if st.button("Classify Article"):
    try:
        if uploaded_file is not None:
            article = uploaded_file.getvalue().decode("utf-8")

        if not article.strip():
            st.warning("Please provide a news article.")
        else:
            st.info("The trained model will be integrated here.")
    except UnicodeDecodeError:
        st.error("Please upload a valid UTF-8 text file.")