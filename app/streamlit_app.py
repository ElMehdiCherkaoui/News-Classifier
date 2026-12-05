import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import FINAL_MODEL_PATH, VOCABULARY_PATH
from src.inference import (
    load_preprocessing_artifacts,
    load_saved_model,
    predict_article,
)

st.set_page_config(
    page_title="AG News Classifier",
    page_icon="📰",
    layout="centered",
)

st.title("AG News Classification")
st.write(
    "Classify news articles into **World**, **Sports**, "
    "**Business**, or **Sci/Tech**."
)


@st.cache_resource
def load_artifacts():
    model_path = ROOT / "models" / "final" / "best_news_classifier.keras"
    model = load_saved_model(model_path)
    vocabulary, max_length = load_preprocessing_artifacts()
    return model, vocabulary, max_length, model_path


try:
    model, vocabulary, max_length, loaded_model_path = load_artifacts()
    st.caption(f"Loaded model: `{loaded_model_path.name}` | Max length: `{max_length}`")
    artifacts_ready = True
except (FileNotFoundError, ValueError) as exc:
    artifacts_ready = False
    st.warning(
        f"{exc}\n\n"
        "Export your trained model and vocabulary first using:\n"
        "```python\n"
        "from src.inference import save_inference_artifacts\n"
        "save_inference_artifacts(best_model, vectorizer.get_vocabulary(), max_length)\n"
        "```\n"
        f"Expected paths: `{FINAL_MODEL_PATH}` and `{VOCABULARY_PATH}`."
    )

article = st.text_area(
    "Enter your news article",
    height=220,
    placeholder="Paste a news headline or article here...",
)

uploaded_file = st.file_uploader(
    "Or upload a text file (.txt)",
    type=["txt"],
)

if st.button("Classify Article", type="primary", disabled=not artifacts_ready):
    try:
        if uploaded_file is not None:
            article = uploaded_file.getvalue().decode("utf-8")

        if not article or not article.strip():
            st.warning("Please provide a news article.")
        else:
            result = predict_article(article, model, vocabulary, max_length)

            st.subheader("Prediction")
            col1, col2 = st.columns(2)
            col1.metric("Predicted Category", result["predicted_label"])
            col2.metric("Confidence", f"{result['confidence']:.1%}")

            st.subheader("Class Probabilities")
            prob_df = (
                pd.DataFrame(
                    [
                        {"Category": label, "Probability": prob}
                        for label, prob in result["probabilities"].items()
                    ]
                )
                .sort_values("Probability", ascending=False)
                .reset_index(drop=True)
            )
            st.bar_chart(prob_df.set_index("Category")["Probability"])

            display_df = prob_df.copy()
            display_df["Probability"] = display_df["Probability"].map(lambda p: f"{p:.2%}")
            st.dataframe(display_df, use_container_width=True, hide_index=True)

            with st.expander("Preprocessing, Tokenization & Padding Details"):
                st.write("**Normalized text:**")
                st.code(result["cleaned_text"], language="text")
                st.write(f"**Tokens ({len(result['tokens'])}):** `{result['tokens'][:20]}`")
                st.write(f"**Token IDs (before padding):** `{result['token_ids'][:20]}`")
                st.write(
                    f"**Padded sequence shape:** `{result['padded_sequence'].shape}` "
                    f"(padded/truncated to `{max_length}`)"
                )
                st.write(f"**Padded sequence preview:** `{result['padded_sequence'][0].tolist()[:20]}`")
    except UnicodeDecodeError:
        st.error("Please upload a valid UTF-8 text file.")
    except ValueError as exc:
        st.warning(str(exc))
