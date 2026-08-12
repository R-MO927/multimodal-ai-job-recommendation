
# Multimodal AI Job Recommendation System

## Project Overview

This project is a Multimodal AI-based Job Recommendation System that recommends suitable jobs based on:

- CV Text Analysis
- Image Understanding
- Deep Learning Embeddings
- Similarity Matching
- Fusion Techniques

The system combines Natural Language Processing (NLP) and Computer Vision techniques to build an intelligent recommendation engine capable of understanding both textual and visual information.

---

# Project Goals

The main goals of this project are:

- Analyze CVs using Deep Learning models
- Understand charts, diagrams, and tables from uploaded images
- Match users with suitable jobs
- Improve recommendation accuracy using multimodal fusion
- Build a professional AI recommendation pipeline

---

# Technologies Used

## Programming Language
- Python

## Libraries and Frameworks

### NLP & Deep Learning
- TensorFlow / Keras
- SentenceTransformers
- Scikit-learn
- NumPy
- Pandas

### Computer Vision
- OpenCV
- CNN
- Vision Transformer (ViT)
- HuggingFace Transformers
- PIL

### Visualization
- Matplotlib

### Deployment
- Streamlit

---

# Dataset Description

## 1) CV Dataset

The CV dataset contains cleaned CV text data.

### Main Column
- final_text

### Number of CVs
- 3500 CVs

---

## 2) Jobs Dataset

The jobs dataset contains job descriptions and job titles.

### Main Columns
- job_title
- job_description

### Number of Jobs
- 3685 Jobs

---

## 3) Image Dataset

The image dataset contains charts, diagrams, and tables.

The dataset was cleaned and reorganized into 3 main categories.

## Final Image Classes

### 1) data_visualization
Includes:
- Bar Charts
- Pie Charts
- Graphs
- Growth Charts

### 2) diagrams
Includes:
- Flowcharts
- System Diagrams

### 3) tables
Includes:
- Tables
- Structured Data Images

---

# Final Dataset Structure

clean_dataset/

- data_visualization/
- diagrams/
- tables/

---

# Project Pipeline

The project was divided into multiple stages.

---

# Stage 1: Text Processing

## Step 1: Data Cleaning

The CV and job description text data were cleaned using:
- Lowercasing
- Removing special characters
- Removing unnecessary symbols
- Handling missing values

---

## Step 2: Tokenization

Tokenizer was used to convert text into sequences.

### Parameters
- num_words = 10000
- oov_token = <OOV>

---

## Step 3: Padding

All sequences were padded to a fixed length.

### max_len
- 150

---

# Stage 2: Text Models

Multiple Deep Learning models were used to extract semantic embeddings from CVs and job descriptions.

---

## 1) RNN Model

### Purpose
Extract sequential text features.

### Output
- CV embeddings
- Job embeddings

### Saved Files
- cv_embeddings_RNN.npy
- job_embeddings_RNN.npy

---

## 2) LSTM Model

### Purpose
Capture long-term dependencies in text.

### Output
- 64-dimensional embeddings

### Saved Files
- cv_embeddings_lstm.npy
- job_embeddings_lstm.npy

---

## 3) GRU Model

### Purpose
Efficient sequence learning with fewer parameters.

### Output
- 128-dimensional embeddings

### Saved Files
- cv_embeddings_gru.npy
- job_embeddings_gru.npy

---

## 4) BERT Model

### Model Used
- all-MiniLM-L6-v2

### Purpose
Generate semantic embeddings using Transformer-based NLP.

### Output
- 384-dimensional embeddings

### Saved Files
- cv_embeddings_bert.npy
- job_embeddings_bert.npy

---

# Stage 3: Text Fusion

The outputs of multiple NLP models were combined together.

## Models Used in Fusion
- RNN
- LSTM
- GRU
- BERT

---

## Fusion Techniques

### 1) Normalization
Embeddings were normalized before fusion.

### 2) Weighted Fusion
Different weights were assigned to embeddings.

### 3) Concatenation
Embeddings were concatenated together.

---

## Final Text Embeddings

### Shapes
- CV Fusion Shape: (1065, 576)
- Job Fusion Shape: (3685, 576)

### Saved Files
- cv_fusion.npy
- job_fusion.npy

---

# Stage 4: Image Models

Two Computer Vision models were used.

---

## 1) CNN Model

### Purpose
Extract visual features from charts, diagrams, and tables.

### Validation Accuracy
- Approximately 86%

### Output
- 128-dimensional image embeddings

### Saved File
- cnn_image_embeddings.npy

---

## 2) Vision Transformer (ViT)

### Model Used
- google/vit-base-patch16-224

### Purpose
Extract advanced image representations.

### Output
- 768-dimensional image embeddings

### Saved File
- vit_image_embeddings.npy

---

# Stage 5: Image Fusion

CNN and ViT embeddings were fused together.

## Fusion Process

### 1) Normalization
Embeddings were normalized.

### 2) Weighted Fusion
- CNN Weight = 0.4
- ViT Weight = 0.6

### 3) Concatenation
Embeddings were concatenated together.

---

## Final Image Embeddings

### Shape
- (6451, 256)

### Saved File
- final_image_embeddings.npy

---

# Stage 6: Recommendation System

The recommendation system uses:
- Text Similarity
- Image Understanding
- Fusion-based Ranking

---

# Recommendation Logic

## Text Matching

Cosine Similarity was used between:
- CV Fusion Embeddings
- Job Fusion Embeddings

---

## Image Understanding

The image model predicts whether the uploaded image belongs to:
- data_visualization
- diagrams
- tables

---

## Domain Boosting

The image category boosts related jobs.

### Example

If the image belongs to:

### data_visualization
Boost:
- Data Analyst
- Data Scientist
- BI Analyst

### diagrams
Boost:
- Software Engineer
- Backend Engineer

### tables
Boost:
- Reporting Analyst
- Excel Analyst

---

# Final Recommendation Pipeline

CV Text
↓
Text Embeddings
↓
Cosine Similarity
↓
Top Jobs
↓
Image Understanding
↓
Domain Boosting
↓
Final Ranked Recommendations

---

# Final Results

The system successfully:
- Recommended jobs based on CV content
- Understood visual context from uploaded images
- Combined NLP and Vision models
- Generated ranked job recommendations

---

# Challenges Faced

## 1) Embedding Dimension Mismatch

Different models generated embeddings with different dimensions.

### Solution
- Normalization
- Weighted Fusion
- Concatenation

---

## 2) Dataset Imbalance

Some image classes had more samples than others.

### Solution
- Data augmentation
- Validation split

---

## 3) Fusion Complexity

Combining text and image representations required careful design.

### Solution
- Separate Text and Image systems
- Use image as a boosting/context layer

---

# Future Improvements

Potential future improvements include:
- Fine-tuning BERT
- Fine-tuning ViT
- Real-time recommendation API
- Better multimodal fusion strategies
- User feedback learning
- Explainable AI recommendations

---

# Deployment

The final system is designed to be deployed using Streamlit.

## Features
- Upload CV
- Upload image
- Get top recommended jobs
- View similarity scores
- Visualize results

---

# Final Files Used in Deployment

## Text
- cv_fusion.npy
- job_fusion.npy

## Images
- final_image_embeddings.npy

## Datasets
- final_jobs_dataset.csv
- cv_cleaned.csv

---

# Conclusion

This project demonstrates how Multimodal AI can combine NLP and Computer Vision techniques to build an intelligent recommendation system.

The final system integrates:
- Deep Learning
- NLP
- Computer Vision
- Recommendation Systems
- Fusion Techniques
- Ranking Systems

The project provides a complete AI pipeline from preprocessing to deployment.
