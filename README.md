#### \# AI-Based Academic Text Classification System

#### 

#### \## Problem

#### This project classifies short academic text inputs into predefined subjects (Computer Science, Biology, Physics). The goal is to demonstrate a complete applied AI workflow: data collection, preprocessing, model training, evaluation, versioning, and inference.

#### 

#### \## Dataset

#### The dataset is stored in a CSV file (`ML\_retrain.csv`) with two columns: `sentence` and `label`. Data is initially seeded manually and can be expanded over time by users. New samples are appended rather than overwritten, enabling incremental growth of the dataset.

#### 

#### \## Model Choice

#### The system uses a TF-IDF vectorizer for feature extraction and a Multinomial Naive Bayes classifier for supervised learning. This combination is lightweight, interpretable, and well-suited for text classification on small to medium-sized datasets.

#### 

#### \## Training Workflow

#### Text data is preprocessed by lowercasing and removing short tokens. The dataset is split into training and testing sets to evaluate performance. The model is trained on the training set, evaluated on the test set using accuracy, and then saved along with its corresponding vectorizer.

#### 

#### \## Automatic Retraining Logic

#### User-provided data is collected and tracked with a counter. When a predefined threshold of new samples is reached, the system automatically retrains the model. Each retraining produces a new version of both the model and vectorizer, while pointers always reference the latest active versions.

#### 

#### \## Model Versioning and Logging

#### Each trained model and vectorizer pair is versioned and stored. Evaluation results (accuracy) are logged alongside the model version, enabling performance tracking over time and comparison between iterations.

#### 

#### \## Limitations

#### The system currently supports a limited number of subject classes and is designed for single-machine execution. It does not include a web interface or concurrent multi-user handling. Model performance depends heavily on dataset size and quality.

#### 

