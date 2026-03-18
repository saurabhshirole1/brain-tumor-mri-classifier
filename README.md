# 🧠 Brain Tumor MRI Classifier

A deep learning-based web application that classifies Brain MRI scans into four categories using a **ResNet50 Transfer Learning** model. Built with **TensorFlow/Keras** and deployed via **Streamlit**.

---

## 📌 Project Overview

Brain tumor detection from MRI scans is a critical task in medical imaging. This project automates the classification process using a fine-tuned ResNet50 convolutional neural network, enabling fast and consistent preliminary screening.

> ⚠️ **This tool is for educational purposes only and is not a substitute for professional medical diagnosis.**

---

## 🎯 Tumor Classes

| Class | Description |
|---|---|
| 🔴 **Glioma** | Tumor originating in glial cells of the brain or spinal cord |
| 🟠 **Meningioma** | Tumor in the membranes surrounding the brain; usually benign |
| 🟣 **Pituitary** | Tumor in the pituitary gland at the base of the brain |
| ✅ **No Tumor** | No signs of brain tumor detected in the MRI scan |

---

## 🚀 Features

- 📤 Upload Brain MRI images (JPG, JPEG, PNG)
- 🔍 Real-time AI-based tumor classification
- 📊 Class probability breakdown with visual confidence bars
- 🚫 Automatic rejection of non-MRI (colorful) images
- ⚠️ Low-confidence warning when model is uncertain
- 📄 **Downloadable PDF Diagnostic Report** including:
  - Predicted class and confidence score
  - Clinical overview of the detected condition
  - Recommended next steps
  - Precautions to follow
  - Lifestyle recommendations
  - Warning signs requiring immediate attention

---

## 🗂️ Project Structure

```
brain_tumor_app/
│
├── app.py                          # Main Streamlit application
├── resnet_weights.weights.h5       # Trained model weights
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
└── Brain_Tumor_MRI_Classifier.ipynb  # Training notebook (Jupyter)
```

---

## 🧠 Model Architecture

| Component | Details |
|---|---|
| **Base Model** | ResNet50 (pretrained on ImageNet) |
| **Approach** | Transfer Learning with fine-tuning |
| **Input Size** | 224 × 224 × 3 |
| **Preprocessing** | ResNet50 `preprocess_input` (ImageNet mean subtraction) |
| **Custom Head** | GlobalAveragePooling2D → Dense(256, ReLU) → Dropout(0.4) → Dense(4, Softmax) |
| **Output Classes** | 4 (Glioma, Meningioma, No Tumor, Pituitary) |

---

## 📦 Dataset

- **Source:** [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) by Masoud Nickparvar on Kaggle
- **Classes:** Glioma, Meningioma, No Tumor, Pituitary
- **Format:** JPEG images organized in class folders
- **Access:** Via `kagglehub` in the training notebook

---

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/brain-tumor-app.git
cd brain-tumor-app
```

### 2. Create a Virtual Environment

```bash
python -m venv myenv
myenv\Scripts\activate        # Windows
# source myenv/bin/activate   # Mac/Linux
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Add Model Weights

Place your trained weights file in the project root:
```
brain_tumor_app/
└── resnet_weights.weights.h5   ← here
```

To save weights from your training notebook:
```python
model.save_weights('resnet_weights.weights.h5')
```

### 5. Run the App

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## 📋 Requirements

```
streamlit
numpy
Pillow
tensorflow
reportlab
```

Install all at once:
```bash
pip install -r requirements.txt
```

---

## 🌐 Deployment (Streamlit Cloud)

1. Push your project to GitHub (use **Git LFS** if weights file exceeds 100MB)
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Sign in with GitHub → Click **New App**
4. Select your repository, branch `main`, main file `app.py`
5. Click **Deploy**

Your app will be live at:
```
https://your-username-brain-tumor-app-xxxx.streamlit.app
```

### Git LFS (for large weights file)
```bash
git lfs install
git lfs track "*.h5"
git add .gitattributes
git add .
git commit -m "Brain Tumor MRI Classifier"
git push -u origin main
```

---

## 📄 PDF Report Contents

After each prediction the app generates a downloadable PDF report containing:

| Section | Content |
|---|---|
| **Report Metadata** | Date, time, filename, model details |
| **Result Banner** | Predicted class with confidence score |
| **Probability Table** | All 4 class probabilities with visual bar |
| **Clinical Overview** | What the condition is and key facts |
| **Next Steps** | Specialist to consult, tests to get |
| **Precautions** | Specific do's and don'ts |
| **Lifestyle** | Diet, exercise, sleep recommendations |
| **Warning Signs** | Emergency symptoms to watch for |
| **Disclaimer** | Educational use notice |

---

## 🛡️ MRI Validation

The app includes a built-in image validation check that rejects non-MRI images (selfies, screenshots, color photos) using a **grayscale channel difference heuristic**. MRI scans are inherently grayscale — if an image has significant color content (R, G, B channel variance > threshold), it is rejected before prediction.

---

## ⚠️ Medical Disclaimer

This application is developed for **educational and research purposes only** as part of a Deep Learning Capstone Project. It is **not** a certified medical device and should **not** be used for clinical diagnosis or treatment decisions. Always consult a qualified neurologist, neurosurgeon, or radiologist for medical evaluation.

---

## 👨‍💻 Author

**Saurabh**
Deep Learning Capstone Project — CNN & Transfer Learning
