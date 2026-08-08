import streamlit as st
import torch
import pandas as pd
import time

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)


st.set_page_config(
    page_title="AI Customer Support Intent Classifier",
    page_icon="🤖",
    layout="wide",
)


MODEL_NAME = "Shiraj00/distilbert-customer-support-intent-classifier"


@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    model.eval()
    return tokenizer, model


tokenizer, model = load_model()


st.sidebar.title("🤖 AI Support Assistant")

st.sidebar.markdown("## Model")

st.sidebar.write("**Model:** DistilBERT")

st.sidebar.write("**Task:** Intent Classification")

st.sidebar.write("**Classes:**")

st.sidebar.write("• Complaint")
st.sidebar.write("• Inquiry")
st.sidebar.write("• Request")
st.sidebar.write("• Technical Issue")
st.sidebar.write("• Positive Feedback")

st.sidebar.markdown("---")

st.sidebar.success("Fine-Tuned using Hugging Face Transformers")


st.title("🤖 AI-Powered Customer Support Intent Classification")

st.markdown(
"""
Classify customer support queries using a fine-tuned DistilBERT model.

Simply type a customer message below and click **Predict Intent**.
"""
)


user_input = st.text_area(
    "Customer Query",
    placeholder="Example: The application crashes whenever I click login.",
    height=180,
)


if st.button("🚀 Predict Intent"):

    if len(user_input.strip()) == 0:
        st.warning("Please enter a customer query.")

    else:

        with st.spinner("Analyzing..."):
            time.sleep(1)

            inputs = tokenizer(
                user_input,
                return_tensors="pt",
                truncation=True,
                padding=True,
            )

            # DistilBERT does not use token_type_ids
            inputs.pop("token_type_ids", None)

            with torch.no_grad():
                outputs = model(**inputs)

            probs = torch.softmax(outputs.logits, dim=1)

            pred = torch.argmax(probs, dim=1).item()

            confidence = probs[0][pred].item()

            label = model.config.id2label[pred]

        intent_map = {
            "complaint": "😠 Complaint",
            "technical_issue": "🛠 Technical Issue",
            "request": "📩 Request",
            "inquiry": "❓ Inquiry",
            "feedback_positive": "😊 Positive Feedback",
        }

        st.success("Prediction Completed")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Predicted Intent",
                intent_map.get(label, label),
            )

        with col2:
            st.metric(
                "Confidence",
                f"{confidence*100:.2f}%"
            )

        st.progress(confidence)

        st.markdown("## Prediction Details")

        df = pd.DataFrame(
            {
                "Intent": [intent_map.get(label, label)],
                "Confidence": [f"{confidence*100:.2f}%"],
            }
        )

        st.dataframe(df, use_container_width=True)


st.markdown("---")

st.subheader("📌 Example Queries")

examples = pd.DataFrame(
    {
        "Customer Query": [
            "I was charged twice for my order.",
            "Please reset my password.",
            "The application crashes whenever I login.",
            "What are your working hours?",
            "Your support team was amazing!",
        ],
        "Expected Intent": [
            "Complaint",
            "Request",
            "Technical Issue",
            "Inquiry",
            "Positive Feedback",
        ],
    }
)

st.dataframe(examples, use_container_width=True)

st.markdown("---")

st.markdown(
"""
### 👨‍💻 Developed by Shiraj Hussain

**Project:** AI Customer Support Intent Classification

**Model:** DistilBERT

Built with:

- Hugging Face Transformers
- PyTorch
- Streamlit
"""
)