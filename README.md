# 📚 Book Recommendation System

A Machine Learning-powered Book Recommendation System that helps users discover books based on their interests, favourite books, ratings, popularity, and age-group preferences.

The application combines **Item-Based Collaborative Filtering** with a **Popularity-Based Recommendation approach** to provide personalized and fallback recommendations through an interactive Streamlit web application.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange?logo=scikitlearn" alt="Machine Learning">
  <img src="https://img.shields.io/badge/Interface-Streamlit-red?logo=streamlit" alt="Streamlit">
  <img src="https://img.shields.io/badge/Model-Hugging%20Face-yellow?logo=huggingface" alt="Hugging Face">
  <img src="https://img.shields.io/badge/Status-Deployed-success" alt="Deployed">
</p>

## 🌐 Live Demo

**Try the application:**  
https://book-recommendation-system-1442.streamlit.app/

**GitHub Repository:**  
https://github.com/bhanuprakash227/book-recommendation-system

**Google Colab Notebook:**  
https://colab.research.google.com/drive/18FKt0cEMMtPB7e82MwMgVc_VO38fINj-#scrollTo=Fh3Zy5NOkdly

**Hugging Face Model:**  
https://huggingface.co/bhanuprakash227/book-recommendation-model

---

## 📌 Project Overview

With thousands of books available, readers often find it difficult to identify books that match their interests.

The objective of this project is to develop an intelligent recommendation system that analyzes historical book ratings and user preferences to suggest relevant books.

The system uses collaborative filtering to identify relationships between books based on user rating patterns. It also provides popular-book recommendations when users have not selected any favourite books.

### 🎯 Project Objectives

- Analyze book, user, and rating datasets.
- Perform data cleaning and preprocessing.
- Explore user behaviour and book-rating patterns.
- Build and compare multiple recommendation algorithms.
- Develop personalized book recommendations.
- Implement a popularity-based recommendation fallback.
- Provide genre, rating, and age-group filters.
- Deploy an interactive application using Streamlit.

## ✨ Application Features

### 1. 🔍 Search Books
- Search books using book title or author name.
- Select favourite books from search results.
- Add multiple books to your favourite list.
- Remove selected books or clear the selection.

### 2. 🎯 Personalized Recommendations
- Uses Item-Based Collaborative Filtering.
- Finds books similar to the selected favourite books.
- Calculates recommendation scores using cosine similarity.
- Excludes books already selected by the user.
- Ranks recommendations based on similarity and rating quality.

### 3. 🔥 Popular Book Recommendations
- Displays popular and highly rated books.
- Uses a weighted rating formula.
- Provides recommendations even when no favourite books are selected.
- Filters out books with insufficient rating counts.

### 4. 🎛️ Recommendation Filters

Users can customize recommendations using:

- **Genre:** Filter books by approximate genre classification.
- **Minimum Rating:** Select a minimum average rating.
- **Age Group:** Rank books using rating patterns from a selected age group.
- **Number of Recommendations:** Choose how many books to display.

### 5. 🖼️ Book Details and Cover Images
- Book title and author.
- Average rating and rating count.
- Book cover images using available image sources.
- Fallback image handling when a cover is unavailable.

## 🗂️ Dataset Description

This project uses the **Book-Crossing Dataset**, which contains information about books, users, and book ratings.

Three CSV files are used:

| Dataset | Records | Columns | Description |
|---|---:|---:|---|
| Books.csv | 271,360 | 8 | Book metadata |
| Users.csv | 278,858 | 3 | User information |
| Ratings.csv | 1,149,780 | 3 | User-book ratings |

### Dataset Columns

**Books.csv**
- ISBN
- Book-Title
- Book-Author
- Year-Of-Publication
- Publisher
- Image-URL-S
- Image-URL-M
- Image-URL-L

**Users.csv**
- User-ID
- Location
- Age

**Ratings.csv**
- User-ID
- ISBN
- Book-Rating

### Understanding Ratings

The dataset contains two types of ratings:

- Explicit ratings: Values from 1 to 10.
- Implicit ratings: Value 0, representing an interaction without an explicit rating.

The project separates explicit ratings from zero ratings for rating-based analysis and recommendation modelling.

## ⚙️ Machine Learning Workflow

The project follows a structured end-to-end Machine Learning workflow.

```text
             Raw Datasets
                   |
                   v
          Data Understanding
                   |
                   v
             Data Cleaning
                   |
                   v
          Exploratory Data Analysis
                   |
                   v
         Data Preprocessing
                   |
                   v
        Feature Engineering
                   |
                   v
          Data Transformation
                   |
                   v
          Train-Test Split
                   |
                   v
       Recommendation Models
                   |
                   v
          Model Evaluation
                   |
                   v
       Hybrid Recommendation
                   |
                   v
        Model Serialization
                   |
                   v
       Hugging Face Hosting
                   |
                   v
        Streamlit Deployment
```

## 🧹 Data Preprocessing

The following preprocessing operations were performed:

1. Loaded all three CSV datasets.
2. Inspected dataset dimensions, column names, and data types.
3. Checked missing values and duplicate records.
4. Handled missing book authors and publishers.
5. Processed invalid and missing publication years.
6. Handled missing and invalid user ages.
7. Separated explicit and implicit ratings.
8. Merged book metadata with ratings.
9. Calculated book-level statistics.
10. Calculated user-level statistics.
11. Filtered users and books with insufficient rating activity.
12. Prepared sparse matrices for collaborative filtering.

### Feature Engineering

The following features were created:

| Feature | Description |
|---|---|
| Rating_Count | Number of ratings received by a book |
| Average_Rating | Average explicit rating |
| Rating_Std | Standard deviation of ratings |
| Weighted_Rating | Popularity-adjusted rating score |
| Total_Ratings | Total ratings submitted by a user |
| Average_Rating | Average rating given by a user |
| Age_Group | Group created from user age |
| Genre | Approximate genre inferred from book titles |

### Weighted Rating

To reduce the impact of books with very few ratings, a weighted rating formula is used.

\[
WR=\frac{v}{v+m}R+\frac{m}{v+m}C
\]

Where:

- \(WR\) = Weighted Rating
- \(v\) = Number of ratings for a book
- \(m\) = Minimum rating threshold
- \(R\) = Average rating of the book
- \(C\) = Overall average rating

This approach balances a book's average rating with the number of ratings it has received.

## 🤖 Recommendation Algorithms

Multiple recommendation approaches were implemented and evaluated.

### 1. Popularity-Based Recommendation

Recommends books based on their popularity and weighted rating.

**Working:**
- Calculate average book ratings.
- Count the number of ratings.
- Calculate weighted ratings.
- Filter books with insufficient ratings.
- Rank books using weighted rating and rating count.

### 2. Bias-Based Recommendation

Uses global, user, and item rating biases to estimate expected ratings.

This approach captures differences in users' rating behaviour and the general popularity of individual books.

### 3. Item-Based Collaborative Filtering

This is the primary personalized recommendation approach used in the application.

**Working:**
1. Construct a user-item rating matrix.
2. Convert the matrix into a sparse representation.
3. Calculate similarities between books.
4. Use cosine distance to identify similar books.
5. Find neighbours of the user's favourite books.
6. Calculate recommendation scores.
7. Exclude already selected books.
8. Rank and display recommended books.

**Cosine Similarity:**

\[
\text{Similarity}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
\]

Books with similar rating patterns receive higher similarity scores.

### 4. User-Based Collaborative Filtering

Identifies users with similar rating behaviour and uses their preferences to recommend books.

### 5. Singular Value Decomposition (SVD)

A matrix factorization approach was also evaluated to learn latent relationships between users and books.

## 📊 Model Evaluation

Models were evaluated using Root Mean Squared Error (RMSE) and Mean Absolute Error (MAE).

| Model | RMSE | MAE |
|---|---:|---:|
| Bias-Based | 1.5680 | 1.2149 |
| Popularity-Based | 1.7396 | 1.3804 |
| Item-Based KNN | 1.7532 | 1.3349 |
| User-Based KNN | 1.8467 | 1.4512 |
| SVD | 7.8236 | 7.6125 |

### Evaluation Metrics

**Root Mean Squared Error (RMSE)**

Measures the square root of the average squared prediction error.

\[
RMSE=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2}
\]

**Mean Absolute Error (MAE)**

Measures the average absolute difference between actual and predicted ratings.

\[
MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat y_i|
\]

### Evaluation Summary

- Bias-Based achieved the lowest RMSE and MAE among the evaluated models.
- Item-Based KNN is used for personalized top-N recommendations.
- Popularity-Based recommendation provides a fallback when users have not selected favourite books.
- Rating prediction metrics and top-N recommendation quality measure different aspects of a recommendation system.

## 🏗️ Project Architecture

The application uses the following architecture:

```text
       User
        |
        v
   Streamlit UI
        |
        v
  Search / Favourite Books
        |
        v
 Recommendation Engine
        |
        +----------------------+
        |                      |
        v                      v
 Item-Based KNN          Popularity-Based
        |                      |
        +----------+-----------+
                   |
                   v
          Apply User Filters
                   |
                   v
          Rank Recommendations
                   |
                   v
           Display Book Results
                   |
                   v
             User Interface
```

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Sparse Matrices | SciPy |
| Model Serialization | Joblib |
| Web Application | Streamlit |
| Model Hosting | Hugging Face Hub |
| Image Processing | Pillow |
| HTTP Requests | Requests |
| Development Environment | Google Colab |
| Version Control | Git, GitHub |
| Deployment | Streamlit Community Cloud |

## 📁 Project Structure

```text
book-recommendation-system/
│
├── app.py
│
├── requirements.txt
│
├── README.md
│
└── .gitignore
```

The trained model is hosted separately on Hugging Face to avoid storing a large model file directly in the GitHub repository.

The original datasets and model-development notebook are available separately.

## 🚀 Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/bhanuprakash227/book-recommendation-system.git
```

### Step 2: Navigate to the Project Folder

```bash
cd book-recommendation-system
```

### Step 3: Create a Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate it:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📦 Requirements

The application uses the following Python libraries:

```text
streamlit
pandas
numpy
scipy
scikit-learn
joblib
huggingface_hub
requests
pillow
```

Install all dependencies using:

```bash
pip install -r requirements.txt
```

## ☁️ Model Hosting and Deployment

The trained recommendation model is stored on Hugging Face.

**Hugging Face Repository:**  
https://huggingface.co/bhanuprakash227/book-recommendation-model

The Streamlit application downloads the trained model using `huggingface_hub`.

```python
from huggingface_hub import hf_hub_download
import joblib

model_path = hf_hub_download(
    repo_id="bhanuprakash227/book-recommendation-model",
    filename="book_recommendation_model.pkl",
    repo_type="model"
)

data = joblib.load(model_path)
```

### Deployment Workflow

1. Develop and train the recommendation models in Google Colab.
2. Save the trained model using Joblib.
3. Upload the model artifact to Hugging Face.
4. Develop the Streamlit application.
5. Upload application files to GitHub.
6. Connect the GitHub repository to Streamlit Community Cloud.
7. Deploy the application.
8. Access the live recommendation system through the public URL.

## 🔮 Future Enhancements

The following improvements can be considered in future versions:

- Integrate more accurate book genre metadata.
- Improve recommendation ranking using additional user preferences.
- Introduce content-based filtering using book descriptions.
- Develop a more advanced hybrid recommendation algorithm.
- Improve top-N recommendation evaluation.
- Add user authentication and saved reading lists.
- Improve book cover availability.
- Add multilingual book recommendations.
- Explore deep learning-based recommendation techniques.

## ⚠️ Limitations

- The dataset contains missing user-age and book metadata values.
- Genre labels are approximate and inferred from book titles rather than verified genre metadata.
- Recommendations depend on historical rating patterns.
- New books and users may suffer from the cold-start problem.
- Book cover availability depends on external image sources.
- Age-group recommendations reflect historical rating preferences and should not be interpreted as age-suitability ratings.

## 👨‍💻 Author

**Ravula Bhanu Prakash**

Computer Science Graduate | Data Science & Machine Learning Enthusiast

- GitHub: https://github.com/bhanuprakash227
- Project Repository: https://github.com/bhanuprakash227/book-recommendation-system

## ⭐ Support

If you find this project useful, please consider giving the repository a ⭐ on GitHub.

Your feedback and suggestions are welcome!

---

<p align="center">
  <b>📚 Discover Your Next Favourite Book!</b><br>
  Built with Python, Machine Learning, and Streamlit.
</p>
