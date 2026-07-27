# 🌿 Plant Disease Detection System using ResNet50

An AI-powered Plant Disease Detection System built using **TensorFlow**, **Keras**, and **ResNet50 Transfer Learning**. The model classifies plant leaf images into multiple healthy and diseased categories, helping farmers and researchers detect crop diseases quickly and accurately.

---

# 📖 Project Overview

This project uses a pre-trained **ResNet50** Convolutional Neural Network (CNN) with Transfer Learning to identify plant diseases from leaf images.

The model was trained on the **PlantVillage Dataset**, achieving high classification accuracy across multiple disease categories.

---

# 🚀 Features

- 🌱 Detects multiple plant diseases
- 🍅 Supports Tomato, Potato and Pepper plants
- 🧠 Deep Learning based image classification
- ⚡ ResNet50 Transfer Learning
- 📷 Predict disease from any leaf image
- 📊 High accuracy model
- 💾 Trained model saved in `.keras` format
- 🖥️ Easy prediction using Python script
- 📈 Suitable for agriculture and smart farming applications

---

# 🧠 AI Model

- Model : ResNet50
- Framework : TensorFlow / Keras
- Learning Method : Transfer Learning
- Image Size : 224 × 224
- Output : Disease Class Prediction

---

# 🌿 Disease Classes

The model can classify the following diseases:

| Plant | Disease |
|--------|----------|
| Pepper | Bacterial Spot |
| Pepper | Healthy |
| Potato | Early Blight |
| Potato | Late Blight |
| Potato | Healthy |
| Tomato | Bacterial Spot |
| Tomato | Early Blight |
| Tomato | Late Blight |
| Tomato | Leaf Mold |
| Tomato | Septoria Leaf Spot |
| Tomato | Spider Mites |
| Tomato | Target Spot |
| Tomato | Mosaic Virus |
| Tomato | Yellow Leaf Curl Virus |
| Tomato | Healthy |

---

# 📂 Project Structure

```text
Plant-Disease-System
│
├── dataset/
│   └── PlantVillage/
│
├── save_model/
│   └── resnet50_plant_disease.keras
│
├── Train.py
├── predict.py
├── testimg.jpg
├── README.md
├── requirements.txt
└── .gitignore
```

---

# ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/Darchol2677/Plant-Disease-System.git
```

Move inside project

```bash
cd Plant-Disease-System
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Train the Model

```bash
python Train.py
```
The trained model is uploded in save_model/ if you want you can use this model or train the model from your dataset
The trained model will be saved in

```
save_model/  
```

---

# 🔍 Predict Disease

```bash
python predict.py
```

The model will classify the uploaded plant leaf image and display the predicted disease.

---

# 📊 Dataset

Dataset Used:

**PlantVillage Dataset**

Contains thousands of labeled images of healthy and diseased plant leaves.

Supported Plants:

- Tomato
- Potato
- Pepper

---

# 🛠 Tech Stack

## Programming Language

- Python

## Deep Learning

- TensorFlow
- Keras
- ResNet50

## Libraries

- NumPy
- OpenCV
- Matplotlib
- Pillow

---

# 📈 Model Performance

| Metric | Value |
|---------|-------|
| Model | ResNet50 |
| Transfer Learning | Yes |
| Dataset | PlantVillage |
| Classes | 15 |
| Image Size | 224×224 |
| val accurancy | 97.67881035|



# 🔮 Future Improvements

- Support more plant species
- Mobile Application
- Real-time Webcam Detection
- Flask Web Dashboard
- Disease Severity Detection
- Fertilizer Recommendation
- Treatment Suggestions

---

# 👨‍💻 Author

**Yash Satyawan Pawar**

AI & Machine Learning Enthusiast

GitHub:
https://github.com/Darchol2677
