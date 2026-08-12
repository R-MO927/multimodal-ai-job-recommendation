# Multimodal AI Job Recommendation System

> A multimodal AI-based job recommendation system that combines custom data collection, Natural Language Processing, Computer Vision, Deep Learning embeddings, similarity matching, and multimodal fusion to recommend suitable job opportunities.

---

## Overview

This project implements a **Multimodal AI Job Recommendation System** designed to recommend suitable jobs by combining both textual and visual information.

The system analyzes:

- CV text
- Job titles and descriptions
- Uploaded images containing charts, diagrams, and tables

The project combines data collected from multiple sources, including **web-scraped data and publicly available Kaggle datasets**. The collected data was cleaned, prepared, standardized, and merged before being used in the Machine Learning and Deep Learning pipelines.

Multiple Deep Learning and Computer Vision models were explored to generate meaningful representations from text and images. These representations were then combined using embedding fusion techniques and used in a similarity-based recommendation pipeline.

The project explores the integration of:

- Data Collection
- Web Scraping
- Data Cleaning
- Data Integration
- Natural Language Processing
- Deep Learning
- Computer Vision
- Transformer Models
- Embedding Generation
- Multimodal Fusion
- Similarity Matching
- Recommendation Systems
- Streamlit Deployment

---

# Project Objectives

The main objectives of this project are to:

- Collect and prepare data from multiple sources.
- Combine web-scraped data with publicly available datasets.
- Clean and standardize the collected data.
- Analyze CVs and job descriptions using Deep Learning models.
- Extract semantic representations from textual data.
- Understand visual context from uploaded images.
- Generate image embeddings using CNN and Vision Transformer models.
- Explore multiple Deep Learning architectures for text representation.
- Combine embeddings from different models using fusion techniques.
- Match users with suitable job opportunities.
- Improve recommendations using visual context and domain-based boosting.
- Build an end-to-end multimodal recommendation pipeline.
- Integrate the final system into an interactive Streamlit application.

---

# System Architecture

```text
                    Multimodal AI Job Recommendation
                                │
                                ↓
                       Data Collection
                                │
                ┌───────────────┴───────────────┐
                │                               │
          Web-Scraped Data                 Kaggle Data
                │                               │
                └───────────────┬───────────────┘
                                ↓
                     Data Cleaning & Merging
                                │
                ┌───────────────┴───────────────┐
                │                               │
          Text Pipeline                    Image Pipeline
                │                               │
       CVs + Job Descriptions             Charts / Diagrams / Tables
                │                               │
       Text Preprocessing                  Image Processing
                │                               │
       RNN / LSTM / GRU / BERT             CNN + ViT
                │                               │
        Text Embeddings                    Image Embeddings
                │                               │
          Text Fusion                       Image Fusion
                │                               │
                └───────────────┬───────────────┘
                                ↓
                      Recommendation Engine
                                │
                    Similarity + Boosting
                                │
                                ↓
                       Ranked Job Results
                                │
                                ↓
                         Streamlit App
```

---

# Data Collection & Integration

A significant part of this project involved preparing and integrating the data required by the recommendation system.

The project used data from multiple sources, including:

- Web-scraped data collected as part of the project.
- Publicly available datasets obtained from Kaggle.

The collected datasets were cleaned, standardized, and merged before being used in the downstream Machine Learning and Deep Learning pipelines.

### Data Preparation Workflow

```text
Web Scraping
      +
Kaggle Datasets
      ↓
Data Cleaning
      ↓
Data Standardization
      ↓
Data Integration & Merging
      ↓
Unified Datasets
      ↓
Text & Image Processing
      ↓
Deep Learning Pipelines
```

This stage helped create consistent data structures that could be used across the NLP, Computer Vision, embedding, fusion, and recommendation components.

---

# Datasets

The project uses three main types of data.

## 1. CV Dataset

The CV dataset contains cleaned CV text data.

### Main Column

```text
final_text
```

### Dataset Size

```text
3,500 CVs
```

The CV data was prepared from multiple sources and processed to create a unified textual representation suitable for Deep Learning models.

---

## 2. Jobs Dataset

The jobs dataset contains job titles and job descriptions.

### Main Columns

```text
job_title
job_description
```

### Dataset Size

```text
3,685 Jobs
```

The job data was prepared through data collection, cleaning, and integration before being used for recommendation and similarity matching.

---

## 3. Image Dataset

The image dataset contains visual information such as:

- Charts
- Graphs
- Flowcharts
- System diagrams
- Tables
- Structured data images

The image dataset was cleaned and reorganized into three main categories.

### Final Image Classes

#### data_visualization

Includes:

- Bar charts
- Pie charts
- Graphs
- Growth charts

#### diagrams

Includes:

- Flowcharts
- System diagrams

#### tables

Includes:

- Tables
- Structured data images

### Final Dataset Structure

```text
clean_dataset/
│
├── data_visualization/
├── diagrams/
└── tables/
```

---

# Stage 1 — Text Processing

The first stage focuses on preparing CV and job description text for Deep Learning models.

## Data Cleaning

The text data was cleaned using:

- Lowercasing
- Removing special characters
- Removing unnecessary symbols
- Handling missing values

---

## Tokenization

A tokenizer was used to convert text into numerical sequences.

### Parameters

```text
num_words = 10000
oov_token = <OOV>
```

---

## Padding

All sequences were padded to a fixed length.

### Maximum Sequence Length

```text
max_len = 150
```

The resulting sequences were used as input for the sequential Deep Learning models.

---

# Stage 2 — Text Deep Learning Models

Multiple Deep Learning models were explored to extract representations from CVs and job descriptions.

The models include:

- RNN
- LSTM
- GRU
- BERT-based embeddings

Using multiple architectures allowed the project to explore different approaches to text representation and compare their resulting embeddings.

---

## 1. RNN

### Purpose

The RNN model was used to extract sequential features from CV and job description text.

### Output

The model generated:

- CV embeddings
- Job embeddings

### Saved Outputs

```text
cv_embeddings_RNN.npy
job_embeddings_RNN.npy
```

---

## 2. LSTM

### Purpose

The LSTM model was used to capture long-term dependencies within text sequences.

### Embedding Dimension

```text
64
```

### Saved Outputs

```text
cv_embeddings_lstm.npy
job_embeddings_lstm.npy
```

---

## 3. GRU

### Purpose

The GRU model was used for efficient sequence learning with fewer parameters than traditional recurrent architectures.

### Embedding Dimension

```text
128
```

### Saved Outputs

```text
cv_embeddings_gru.npy
job_embeddings_gru.npy
```

---

## 4. BERT-Based Embeddings

A Transformer-based embedding model was used to generate semantic representations.

### Model

```text
all-MiniLM-L6-v2
```

### Embedding Dimension

```text
384
```

### Saved Outputs

```text
cv_embeddings_bert.npy
job_embeddings_bert.npy
```

The model provides semantic representations of CV and job description text that can be used for similarity matching.

---

# Stage 3 — Text Fusion

The outputs of multiple text models were combined to create unified representations.

## Models Used

```text
RNN
LSTM
GRU
BERT
```

---

## Fusion Techniques

### 1. Normalization

The embeddings were normalized before fusion.

### 2. Weighted Fusion

Different weights were assigned to embeddings generated by the different models.

### 3. Concatenation

The embeddings were concatenated to create combined representations.

---

## Final Text Embeddings

### CV Fusion Shape

```text
(1065, 576)
```

### Job Fusion Shape

```text
(3685, 576)
```

### Saved Outputs

```text
cv_fusion.npy
job_fusion.npy
```

---

# Stage 4 — Computer Vision Models

The image pipeline uses two Computer Vision approaches:

- Convolutional Neural Network (CNN)
- Vision Transformer (ViT)

These models were used to extract visual representations from charts, diagrams, and tables.

---

## 1. CNN

### Purpose

The CNN model was used to extract visual features from the image dataset.

### Validation Accuracy

Approximately:

```text
86%
```

### Embedding Dimension

```text
128
```

### Saved Output

```text
cnn_image_embeddings.npy
```

---

## 2. Vision Transformer

### Model

```text
google/vit-base-patch16-224
```

### Purpose

The Vision Transformer was used to extract advanced image representations from the visual dataset.

### Embedding Dimension

```text
768
```

### Saved Output

```text
vit_image_embeddings.npy
```

---

# Stage 5 — Image Fusion

The CNN and ViT representations were combined to create a unified image representation.

## Fusion Process

### Normalization

The embeddings were normalized before fusion.

### Weighted Fusion

The following weights were used:

```text
CNN = 0.4
ViT = 0.6
```

### Concatenation

The normalized and weighted embeddings were combined through concatenation.

---

## Final Image Embeddings

### Shape

```text
(6451, 256)
```

### Saved Output

```text
final_image_embeddings.npy
```

---

# Stage 6 — Recommendation System

The recommendation engine combines:

- Text similarity
- Image understanding
- Domain-based boosting
- Fusion-based ranking

The goal is to rank jobs according to their relevance to the user's CV and the visual context provided.

---

# Text Matching

Cosine Similarity is used to compare:

```text
CV Fusion Embeddings
        ↕
Job Fusion Embeddings
```

The similarity scores are used to identify job descriptions that are most relevant to the CV representation.

---

# Image Understanding

The image pipeline predicts whether an uploaded image belongs to one of the following categories:

```text
data_visualization
diagrams
tables
```

The predicted category is then used as additional contextual information for the recommendation process.

---

# Domain Boosting

The predicted image category can provide an additional boost to jobs related to the visual context.

## data_visualization

Related job domains include:

- Data Analyst
- Data Scientist
- BI Analyst

## diagrams

Related job domains include:

- Software Engineer
- Backend Engineer

## tables

Related job domains include:

- Reporting Analyst
- Excel Analyst

This contextual information is incorporated into the final recommendation ranking.

---

# Final Recommendation Pipeline

```text
CV Text
   ↓
Text Preprocessing
   ↓
RNN / LSTM / GRU / BERT
   ↓
Text Embeddings
   ↓
Text Fusion
   ↓
Cosine Similarity
   ↓
Top Job Candidates
   ↓
Image Understanding
   ↓
Domain Boosting
   ↓
Final Ranking
   ↓
Recommended Jobs
```

---

# Results

The developed system successfully:

- Recommended jobs based on CV content.
- Generated semantic representations using multiple Deep Learning models.
- Extracted visual representations using CNN and ViT.
- Combined NLP and Computer Vision representations.
- Used image categories as additional recommendation context.
- Generated ranked job recommendations.

---

# Challenges & Solutions

## 1. Embedding Dimension Mismatch

Different models generated embeddings with different dimensions.

### Approach

The project addressed this through:

- Normalization
- Weighted fusion
- Concatenation

---

## 2. Dataset Imbalance

Some image classes contained more samples than others.

### Approach

The project used:

- Data augmentation
- Validation split

---

## 3. Fusion Complexity

Combining text and image representations required a structured design.

### Approach

The system separated the text and image pipelines and used the image information as an additional boosting and contextual layer.

---

# Deployment

The final system is designed to be integrated into an interactive **Streamlit** application.

## Main Features

- Upload a CV
- Upload an image
- Generate job recommendations
- Display similarity scores
- Visualize recommendation results

---

# Deployment Outputs

The main representations used by the deployment pipeline include:

## Text

```text
cv_fusion.npy
job_fusion.npy
```

## Images

```text
final_image_embeddings.npy
```

## Datasets

```text
final_jobs_dataset.csv
cv_cleaned.csv
```

---

# Technologies & Tools

## Programming Language

- Python

## Deep Learning & NLP

- TensorFlow / Keras
- SentenceTransformers
- Scikit-learn
- NumPy
- Pandas

## Computer Vision

- OpenCV
- CNN
- Vision Transformer (ViT)
- HuggingFace Transformers
- PIL

## Visualization

- Matplotlib

## Application & Deployment

- Streamlit

## Development & Version Control

- Jupyter Notebook
- Git
- GitHub

---

# Project Structure

```text
multimodal-ai-job-recommendation/
│
├── README.md
│
├── notebooks/
│   ├── project_Deep_learning_(2).ipynb
│   ├── RNN.ipynb
│   ├── LSTM.ipynb
│   ├── GRU.ipynb
│   ├── BERT.ipynb
│   ├── CNN (1).ipynb
│   └── ViT.ipynb
│
├── data/
│
├── embeddings/
│
├── fusion/
│
└── streamlit/
```

> The exact repository structure may vary depending on the final organization and size of the project files.

---

# Future Improvements

Potential improvements include:

- Fine-tuning the BERT-based model.
- Fine-tuning the Vision Transformer.
- Exploring more advanced multimodal fusion strategies.
- Developing a real-time recommendation API.
- Incorporating user feedback into the recommendation process.
- Improving recommendation explainability.
- Developing Explainable AI components for recommended jobs.

---

# Conclusion

This project demonstrates how **Multimodal AI** can combine Natural Language Processing and Computer Vision to build an intelligent job recommendation system.

The system integrates:

- Data Collection
- Web Scraping
- Data Cleaning
- Data Integration
- Deep Learning
- Natural Language Processing
- Computer Vision
- Text Embeddings
- Image Embeddings
- Multimodal Fusion
- Similarity Matching
- Recommendation and Ranking

The project provides an end-to-end workflow starting from data collection and preparation, through representation learning and multimodal fusion, to similarity-based ranking and interactive deployment.

---

# Author

**Rahma Mohamed**

Data Science Student | Machine Learning & AI

---

> This project was developed as part of my practical learning journey in Deep Learning, NLP, Computer Vision, Multimodal AI, and Recommendation Systems.