import streamlit as st
import joblib

# --------------------------
# Page Configuration
# --------------------------
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered"
)

# --------------------------
# Custom CSS Styling
# --------------------------
st.markdown("""
<style>

body {
    background: linear-gradient(135deg, #141e30, #243b55);
}

.main-title {
    text-align: center;
    font-size: 48px;
    font-weight: bold;
    color: white;
    margin-top: 50px;
}

.subtitle {
    text-align: center;
    font-size: 20px;
    color: #d3d3d3;
    margin-bottom: 40px;
}

.card {
    background-color: white;
    padding: 30px;
    border-radius: 15px;
    box-shadow: 0px 10px 25px rgba(0,0,0,0.2);
}

.stButton>button {
    background-color: #141e30;
    color: white;
    border-radius: 8px;
    height: 3em;
    width: 100%;
    font-size: 18px;
}

.footer {
    text-align: center;
    color: #cccccc;
    margin-top: 60px;
    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)

# --------------------------
# Landing Section
# --------------------------
st.markdown('<div class="main-title">📰 Fake News Detection System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI Powered News Authenticity Analyzer</div>', unsafe_allow_html=True)

st.markdown("---")

# --------------------------
# Load Model
# --------------------------
model = joblib.load("model/model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

# --------------------------
# Card Section
# --------------------------
with st.container():
    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.subheader("Enter News Article")
    user_input = st.text_area("", height=200)

    if st.button("🚀 Analyze Now"):
        if user_input.strip() != "":
            input_vec = vectorizer.transform([user_input])
            prediction = model.predict(input_vec)[0]
            probability = model.predict_proba(input_vec).max() * 100

            st.markdown("---")

            if prediction == "FAKE":
                st.error("🚨 This News is FAKE")
            else:
                st.success("✅ This News is REAL")

            st.progress(int(probability))
            st.write(f"Confidence Score: {probability:.2f}%")

        else:
            st.warning("Please enter news content first.")

    st.markdown('</div>', unsafe_allow_html=True)

# --------------------------
# Footer
# --------------------------
st.markdown('<div class="footer">Built with Machine Learning & Streamlit</div>', unsafe_allow_html=True)