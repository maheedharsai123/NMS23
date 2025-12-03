import streamlit as st
import numpy as np
import tensorflow as tf
from sentence_transformers import SentenceTransformer
from PIL import Image
import os

# Config
st.set_page_config(
    layout="wide", 
    page_title="Multimodal  Fake News Detector",
    page_icon="🔍"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 2rem 0;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    
    .input-section {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        border: 2px solid #e9ecef;
        margin-bottom: 1rem;
    }
    
    .result-box {
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        font-size: 1.2rem;
        font-weight: bold;
        margin-top: 2rem;
    }
    
    .fake-result {
        background-color: #ffe6e6;
        border: 3px solid #ff4444;
        color: #cc0000;
    }
    
    .real-result {
        background-color: #e6ffe6;
        border: 3px solid #44ff44;
        color: #006600;
    }
    
    .metric-container {
        background-color: white;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
    }
    
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-size: 1.2rem;
        font-weight: bold;
        padding: 0.75rem;
        border-radius: 10px;
        border: none;
        transition: transform 0.2s;
    }
    
    .stButton>button:hover {
        transform: scale(1.02);
    }
</style>
""", unsafe_allow_html=True)

# -----------------------
# Helper: compatibility shim for InputLayer
# -----------------------
def get_compat_inputlayer(default_shape=None):
    from tensorflow.keras.layers import InputLayer as KInputLayer
    import copy

    class CompatInputLayer(KInputLayer):
        @classmethod
        def from_config(cls, config):
            cfg = copy.deepcopy(config)

            if 'shape' not in cfg:
                if 'batch_shape' in cfg and cfg['batch_shape'] is not None:
                    bs = cfg.pop('batch_shape')
                    if isinstance(bs, (list, tuple)) and len(bs) >= 2 and bs[0] is None:
                        cfg['shape'] = tuple(bs[1:])
                    else:
                        cfg['shape'] = tuple(bs)
                elif 'batch_input_shape' in cfg and cfg['batch_input_shape'] is not None:
                    bs = cfg.pop('batch_input_shape')
                    if isinstance(bs, (list, tuple)) and len(bs) >= 2 and bs[0] is None:
                        cfg['shape'] = tuple(bs[1:])
                    else:
                        cfg['shape'] = tuple(bs)
                elif 'input_shape' in cfg and cfg['input_shape'] is not None:
                    ish = cfg.pop('input_shape')
                    cfg['shape'] = tuple(ish) if isinstance(ish, (list, tuple)) else (ish,)
                elif default_shape is not None:
                    if isinstance(default_shape, int):
                        cfg['shape'] = (default_shape,)
                    else:
                        cfg['shape'] = tuple(default_shape)
                else:
                    raise TypeError(
                        "CompatInputLayer.from_config: missing 'shape' and no fallback."
                    )

            cfg.pop("batch_shape", None)
            cfg.pop("batch_input_shape", None)

            return super().from_config(cfg)

    return CompatInputLayer

# -----------------------
# Load resources (cached)
# -----------------------
@st.cache_resource
def ld_res():
    emb = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    emb_dim = emb.get_sentence_embedding_dimension()

    CompatInputLayer = get_compat_inputlayer(default_shape=(emb_dim,))

    text_model = None
    h5_path = 'fake_news_detector.h5'
    savedmodel_dir = 'fake_news_detector_savedmodel'

    if os.path.exists(h5_path):
        try:
            text_model = tf.keras.models.load_model(
                h5_path,
                custom_objects={'InputLayer': CompatInputLayer},
                compile=False
            )
        except Exception as e_h5:
            if os.path.exists(savedmodel_dir):
                try:
                    text_model = tf.keras.models.load_model(savedmodel_dir, compile=False)
                except Exception as e_sm:
                    raise RuntimeError(f"Failed to load text model. HDF5 error: {e_h5}, SavedModel error: {e_sm}")
            else:
                raise RuntimeError(f"Failed to load HDF5 model: {e_h5}")
    elif os.path.exists(savedmodel_dir):
        text_model = tf.keras.models.load_model(savedmodel_dir, compile=False)
    else:
        raise FileNotFoundError("No text model found.")

    img_model = None
    img_path_keras = 'cifake_best_cnn.keras'
    img_path_dir = 'cifake_best_cnn'

    if os.path.exists(img_path_keras):
        try:
            img_model = tf.keras.models.load_model(img_path_keras, compile=False)
        except Exception as e_img:
            if os.path.exists(img_path_dir):
                img_model = tf.keras.models.load_model(img_path_dir, compile=False)
            else:
                raise RuntimeError(f"Failed to load image model: {e_img}")
    elif os.path.exists(img_path_dir):
        img_model = tf.keras.models.load_model(img_path_dir, compile=False)
    else:
        raise FileNotFoundError("Image model not found.")

    return emb, text_model, img_model

# -----------------------
# Load resources with error handling
# -----------------------
try:
    with st.spinner("🔄 Loading AI models..."):
        emb_mdl, txt_mdl, img_mdl = ld_res()
except Exception as e:
    st.error("❌ Model loading failed. Please check the error details below.")
    st.exception(e)
    st.stop()

# -----------------------
# UI Layout
# -----------------------
st.markdown("""
<div class="main-header">
    <h1>🔍 Multimodal Fake News Detector</h1>
    <p>Analyze news articles using advanced multimodal ML&DL technology - HARSHITH SANISETTY </p>
</div>
""", unsafe_allow_html=True)

st.markdown("### 📝 Input Your News Content")

col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown('<div class="input-section">', unsafe_allow_html=True)
    st.markdown("#### 📰 News Text")
    u_txt = st.text_area(
        "Paste the news article text here",
        height=250,
        placeholder="Enter the full text of the news article you want to verify...",
        label_visibility="collapsed"
    )
    if u_txt:
        st.info(f"📊 Text length: {len(u_txt)} characters")
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="input-section">', unsafe_allow_html=True)
    st.markdown("#### 🖼️ News Image")
    u_img = st.file_uploader(
        "Upload an image from the news article",
        type=['jpg', 'png', 'jpeg'],
        label_visibility="collapsed"
    )
    if u_img:
        st.image(u_img, caption="Uploaded Image", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# -----------------------
# Analyze Button
# -----------------------
analyze_col1, analyze_col2, analyze_col3 = st.columns([1, 2, 1])
with analyze_col2:
    analyze_button = st.button("🔍 ANALYZE NEWS CONTENT", use_container_width=True)

# -----------------------
# Prediction Logic
# -----------------------
if analyze_button:
    if u_txt and u_img:
        with st.spinner("🤖 ML-DL models are analyzing your content..."):
            # --- Text Processing ---
            try:
                vec = emb_mdl.encode(u_txt).reshape(1, -1)
                p_txt_real = float(txt_mdl.predict(vec, verbose=0)[0][0])
            except Exception as e:
                st.error("❌ Text analysis failed.")
                st.exception(e)
                st.stop()

            # --- Image Processing ---
            try:
                img = Image.open(u_img).convert('RGB')
                img = img.resize((32, 32))
                img_arr = np.array(img) / 255.0
                img_arr = np.expand_dims(img_arr, axis=0)
                p_img_real = float(img_mdl.predict(img_arr, verbose=0)[0][0])
            except Exception as e:
                st.error("❌ Image analysis failed.")
                st.exception(e)
                st.stop()

            # --- Averaging Logic ---
            avg_real = (p_txt_real + p_img_real) / 2.0
            final_fake_prob = 1.0 - avg_real

        # --- Display Results ---
        st.markdown("---")
        st.markdown("### 📊 Analysis Results")
        
        # Metrics in columns
        m1, m2, m3 = st.columns(3)
        
        with m1:
            st.markdown('<div class="metric-container">', unsafe_allow_html=True)
            st.metric("📝 Text Analysis", f"{p_txt_real:.1%}", "Real Probability")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with m2:
            st.markdown('<div class="metric-container">', unsafe_allow_html=True)
            st.metric("🖼️ Image Analysis", f"{p_img_real:.1%}", "Real Probability")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with m3:
            st.markdown('<div class="metric-container">', unsafe_allow_html=True)
            st.metric("🎯 Combined Score", f"{avg_real:.1%}", "Real Probability")
            st.markdown('</div>', unsafe_allow_html=True)

        # Final verdict
        if final_fake_prob > 0.5:
            st.markdown(f"""
            <div class="result-box fake-result">
                🚨 FAKE NEWS DETECTED<br>
                <span style="font-size: 2rem;">{final_fake_prob:.1%}</span><br>
                Confidence Level
            </div>
            """, unsafe_allow_html=True)
            st.warning("⚠️Cross verified confidence result")
        else:
            st.markdown(f"""
            <div class="result-box real-result">
                ✅ LIKELY AUTHENTIC NEWS<br>
                <span style="font-size: 2rem;">{avg_real:.1%}</span><br>
                Confidence Level
            </div>
            """, unsafe_allow_html=True)
            st.success("✓ Our AI models suggest this content appears to be authentic. However, always cross-reference important information.")

        # Additional info
        with st.expander("ℹ️ Understanding the Results"):
            st.markdown("""
            **How it works:**
            - The **Text Analysis** uses natural language processing to detect patterns common in fake news
            - The **Image Analysis** examines visual characteristics and potential manipulations
            - The **Combined Score** averages both analyses for a final verdict
            
            **Important Notes:**
            - Since the image and text are trained on different datasets , the output confidence score is generalized
            """)

    else:
        st.warning("⚠️ Please provide **both text and image** to perform comprehensive analysis.")
        if not u_txt:
            st.info("📝 Missing: News article text")
        if not u_img:
            st.info("🖼️ Missing: News article image")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #6c757d; padding: 1rem;">
    <small>🤖 Powered by AI • Always verify information from multiple sources</small>
</div>
""", unsafe_allow_html=True)