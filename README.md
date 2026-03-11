# 🔍 Fake Profile Detector

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange)
![Status](https://img.shields.io/badge/Project-Active-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

A **Machine Learning based system** that detects whether a social media profile is **Real or Fake** using profile attributes such as followers, posts, and engagement patterns.

This project demonstrates how **data analysis and machine learning** can help identify suspicious accounts used for spam, scams, or misinformation.

---

# 📌 Project Overview

Fake social media profiles are commonly used for:

- Spam campaigns  
- Online scams  
- Fake engagement  
- Misinformation spreading  

This project builds a **classification model** that analyzes profile features and predicts whether the account is **genuine or fake**.

---

# 🚀 Features

✅ Fake profile detection using Machine Learning  
✅ Dataset generation for testing  
✅ Model training and evaluation  
✅ Prediction logging system  
✅ Visualization of model results  

---

# 🗂 Project Structure


Fake_Profile_Detector/
│
├── fake_profile_detector/
│ ├── data/ # Dataset used for training/testing
│ ├── models/ # Saved trained models
│ ├── plots/ # Generated visualizations
│
│ ├── app.py # Main application interface
│ ├── run.py # Script to run the full pipeline
│ ├── train_model.py # Model training script
│ ├── generate_dataset.py # Dataset generation script
│
│ ├── prediction_log.csv # Stores prediction results
│ └── requirements.txt # Project dependencies


---

# 🧠 Machine Learning Workflow

1️⃣ Generate dataset  
2️⃣ Train classification model  
3️⃣ Save trained model  
4️⃣ Run prediction system  
5️⃣ Log predictions and visualize results  

---

# ⚙️ Installation

### 1️⃣ Clone the repository

```bash
git clone https://github.com/Abhinav-2103/Fake_Profile_Detector.git
cd Fake_Profile_Detector
2️⃣ Install dependencies
pip install -r requirements.txt
▶️ Usage
Generate Dataset
python generate_dataset.py
Train the Model
python train_model.py
Run the Application
python app.py

or

python run.py
📊 Output

The project generates:

📄 prediction_log.csv → stores prediction results
📈 plots/ → contains visualization graphs

Example prediction:

Followers	Following	Posts	Prediction
1200	300	150	Real
15	5000	2	Fake
🛠 Technologies Used

Python

Scikit-learn

Pandas

NumPy

Matplotlib

📈 Future Improvements

Use real-world social media datasets

Implement deep learning models

Deploy as a web application

Add API integration with social platforms

👨‍💻 Author

Abhinav Thakur
