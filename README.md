# 🛡️ Temporal-Guard v3.0 (Fully Automated)
> **AI-Powered Diffusion Quality Assurance Gateway & Automated Telemetry Predictor**

Live Global Demo: https://temporal-guard-video-chracter-consistency-prediction.streamlit.app/

## 💻 Project Vision & Real-World Problem Solving
Temporal Inconsistency is the single biggest bottleneck in generative AI video pipelines (Sora, Kling, Runway). After 3-5 seconds of rendering, characters frequently suffer from facial distortions, morphing features, or clothes shifting colors. This **"Temporal Frame Drift"** costs enterprise companies thousands of dollars in wasted cloud GPU hours.

**Temporal-Guard v3.0** completely automates risk management. Instead of forcing casual users to guess technical sliders, the platform integrates an **Automated NLP Feature Extraction Engine**. It scans raw English text prompts, extracts structural complexities instantly, and feeds them into optimized ML models to predict face consistency breakdown **before** a single GPU rendering cycle begins.

---

## 🛠️ Fully Automated Technical Architecture

1. **Automated NLP Telemetry Estimator:** Uses a dynamic text-parsing pipeline to extract continuous and categorical features directly from the user's prompt string:
   - **Prompt Token Count:** Calculates semantic and word length complexity.
   - **Motion Intensity Extractor:** Scans for high-velocity action triggers (`sprinting`, `chase`, `flying`) to scale motion vectors.
   - **Face Pixel Variance Scorer:** Identifies chaotic lighting and environmental prompts (`neon`, `flickering`, `thunderstorm`) to calculate potential feature distortion hazards.
2. **Dual-Inference Core Engine Layer:** Offers an interactive model selection toggle between two elite, optimized production architectures:
   - **XGBoost Classifier Engine:** Delivers cross-validated ensemble tree cuts achieving a `95.29% F1-Score`.
   - **Optimized SVM Classifier Engine:** Built on top of custom **StandardScaler Feature Engineering** to eliminate mathematical scale discrepancies, achieving an elite `96.45% F1-Score` with near-zero False Positives.

---

## 📈 Model Performance & Validation Analytics
Trained on 1,500 rows of highly complex simulated video rendering pipelines, the model comparison proves the impact of rigorous feature engineering:
- **Baseline SVM:** `69.27% F1-Score` (Suffered from scale variances)
- **XGBoost Classifier:** `95.29% F1-Score` (Robust out-of-the-box performance)
- **Optimized SVM (Post StandardScaler Scaling):** **`96.45% F1-Score`** (Massive drop in False Positives & Type I / Type II Errors)

---

## 🚀 Enterprise Tech Stack
- **Languages & Frameworks:** Python, Scikit-Learn, XGBoost, NumPy, Pandas
- **Serialization Pipelines:** Pickle (Decoupled Scaler and Model serialization)
- **Frontend Core:** Streamlit Web UI with Custom Embedded CSS Theme Layers
- **Production Hosting:** GitHub Systems, Streamlit Cloud Core Engines
