# 🚦 Traffic Sign Recognition Using CNN

## 📌 Project Overview

Traffic Sign Recognition is a Deep Learning project that identifies traffic signs from images using a Convolutional Neural Network (CNN).

The project uses the German Traffic Sign Recognition Benchmark (GTSRB) dataset and provides a simple web interface using Streamlit.

## 🎯 Project Objectives

- Identify different types of traffic signs.
- Train a CNN model for image classification.
- Predict traffic sign categories from uploaded images.
- Display prediction results through a Streamlit application.

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- CNN (Convolutional Neural Network)
- Streamlit
- NumPy
- Pillow
- Google Colab
- VS Code

## 📊 Dataset Details

**Dataset:** German Traffic Sign Recognition Benchmark (GTSRB)

- Number of classes: 43
- Training images: 26,640
- Testing images: 12,630
- Validation images: 5,328
- Input image size: 32 × 32 × 3

## 🧠 Model Architecture

The project uses a CNN model with:

- Convolutional layers with 32, 64 and 128 filters.
- Image input size of 32 × 32 × 3.
- Adam optimizer.
- Sparse Categorical Crossentropy loss function.
- Early Stopping.
- ReduceLROnPlateau.

## 📈 Model Performance

- Test Accuracy: **95%**
- Macro Precision: 93%
- Macro Recall: 93%
- Macro F1-Score: 93%

## 💻 Project Structure

```text
TrafficSignRecognition/
│
├── app.py
├── traffic_sign_cnn.keras
├── Test_Stop.png
├── Test_Speed_Limit_50.png
├── .gitignore
└── README.md
```

## 🚀 How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/sarasamans95-bot/TrafficSignRecognition.git
```

### 2. Open the project folder

```bash
cd TrafficSignRecognition
```

### 3. Create a virtual environment

```bash
python3 -m venv .venv
```

### 4. Activate the environment

```bash
source .venv/bin/activate
```

### 5. Install required libraries

```bash
pip install streamlit tensorflow pillow numpy
```

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🖼️ Sample Predictions

The project includes sample traffic sign images:

- Test_Stop.png
- Test_Speed_Limit_50.png

## 👩‍💻 Author

**Sara Saman**

B.Tech – Artificial Intelligence and Machine Learning

## 📌 Conclusion

This project demonstrates how Deep Learning and CNN can be used for traffic sign classification. The trained model achieves 95% test accuracy and is integrated with a Streamlit web application for interactive predictions.
