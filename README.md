# 🧠 Fetal Brain Tumor Detection System

A Deep learning-based web application that analyzes fetal brain ultrasound images to detect and classify brain abnormalities, assisting healthcare professionals in early diagnosis and decision-making.

---

## 📌 Project Overview

This project focuses on detecting fetal brain tumors and abnormalities using ultrasound images with the help of deep learning techniques. The system analyzes medical images and predicts the condition present, helping healthcare professionals with early diagnosis. It uses a fine-tuned **InceptionV3** convolutional neural network capable of classifying scans into different diagnostic categories, deployed as a **Flask web application** with user authentication powered by MySQL.

---

## 🎯 Objectives

- To develop an automated system for detecting fetal brain tumors and abnormalities
- To improve early diagnosis using ultrasound imaging and deep learning
- To apply transfer learning (InceptionV3) for accurate medical image classification
- To provide a user-friendly web interface for healthcare professionals

---

## 🛠️ Technologies Used

| Category | Tools & Libraries |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras, InceptionV3 |
| Data Processing | NumPy, Pandas, OpenCV, Pillow |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, Scikit-image |
| Web Framework | Flask |
| Database | MySQL (Flask-MySQLdb) |
| Development Tools | Jupyter Notebook, VS Code |
| Dataset | Fetal brain ultrasound images |

---


## 🔬 Detected Conditions

The model classifies fetal brain ultrasound images into different categories, including various structural abnormalities, neurological conditions, and normal scans, enabling early and accurate diagnosis.

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- MySQL Server
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/your-username/fetal-brain-tumor-detection.git
cd fetal-brain-tumor-detection

# Install dependencies
pip install -r requirements.txt
```

### Database Setup

1. Start your MySQL server.
2. Create the database and table:

```sql
CREATE DATABASE accounts;
USE accounts;

CREATE TABLE accounts (
    username VARCHAR(50) NOT NULL,
    email    VARCHAR(100) NOT NULL,
    password VARCHAR(255) NOT NULL
);
```

3. Update the database credentials in `app.py`:

```python
app.config['MYSQL_HOST']     = 'localhost'
app.config['MYSQL_USER']     = 'root'
app.config['MYSQL_PASSWORD'] = 'your_password'
app.config['MYSQL_DB']       = 'accounts'
```

### Run the Application

```bash
python app.py
```

Visit `http://localhost:5001` in your browser.

---
