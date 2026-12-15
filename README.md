# construction-ppe-detection
# 🏗️ Construction PPE Detection Using YOLO11n

## Project Overview

This project implements an object detection system using the YOLO11n deep learning model to identify construction workers and Personal Protective Equipment (PPE).

The system detects safety equipment and identifies cases where required protective equipment is missing.

## 🎯 Project Objectives

- Detect construction workers.
- Identify helmets, gloves, vests, boots, and goggles.
- Detect missing personal protective equipment.
- Demonstrate deep learning applications in construction site safety.

## 🧠 Model Information

- Model: YOLO11n
- Framework: Ultralytics
- Dataset: Construction PPE Dataset
- Number of classes: 12
- Training images: 800
- Validation images: 200
- Image size: 640 × 640

## 📊 Model Performance

The first training experiment achieved:

| Metric | Result |
|---|---:|
| Precision | 85.7% |
| Recall | 69.2% |
| mAP50 | 75.6% |
| mAP50-95 | 53.5% |

A second training experiment was also conducted for comparison. The first model achieved better overall validation results and was selected as the final model.

## 🛠️ Technologies Used

- Python
- PyTorch
- YOLO11n
- Ultralytics
- Google Colab
- Streamlit
- GitHub

## 🚀 Web Application

The web application allows users to upload construction site images and detect PPE objects with bounding boxes and confidence scores.

**Deployed Application** (https://colab.research.google.com/drive/16YBtTmaPjmTkKJ4T4VgLPmMc7XlcKoCI?usp=sharing)

## 📓 Training Notebook

The complete training process and experiments are available here:

**Google Colab Notebook:** (https://colab.research.google.com/drive/16YBtTmaPjmTkKJ4T4VgLPmMc7XlcKoCI?usp=sharing)

## 👨‍🎓 Author

**Vusal Pashayev**  
Student ID: 54835  
Vizja University

## Conclusion

This project demonstrates how deep learning and object detection can support construction site safety monitoring by identifying workers and their protective equipment.
