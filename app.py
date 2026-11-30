

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import requests

from io import BytesIO
from PIL import Image
from huggingface_hub import hf_hub_download


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Book Recommendation System",
    page_icon="📚",
    layout="wide"
)


# ==================================================
# 2. CONSTANTS
# ==================================================

MIN_POPULAR_RATINGS = 10
MIN_PERSONALIZED_RATINGS = 5

HF_REPO_ID = "bhanuprakash227/book-recommendation-model"


# ==================================================
# 3. LOAD MODEL
# ==================================================

@st.cache_resource
def load_model():

    model_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename="book_recommendation_model.pkl",
        repo_type="model"
    )

    return joblib.load(model_path)


try:

    data = load_model()

except Exception as e:

    st.error("Unable to load the recommendation model.")
    st.exception(e)
    st.stop()


# ==================================================
# 4. LOAD MODEL DATA
# ==================================================

book_to_idx = {
    str(isbn).strip(): int(index)
    for isbn, index in data["book_to_idx"].items()
}

idx_to_book = {
    int(index): str(isbn).strip()
    for index, isbn in data["idx_to_book"].items()
}

item_indices = data["item_indices"]
item_distances = data["item_distances"]

books_metadata = data["books_metadata"].copy()
age_book_stats = data["age_book_stats"].copy()


# Normalize ISBN
books_metadata["ISBN"] = (
    books_metadata["ISBN"].astype(str).str.strip()
)

age_book_stats["ISBN"] = (
    age_book_stats["ISBN"].astype(str).str.strip()
)

books_metadata = books_metadata.drop_duplicates(
    subset=["ISBN"]
)


# Convert numeric columns
for column in ["Average_Rating", "Rating_Count"]:

    books_metadata[column] = pd.to_numeric(
        books_metadata[column],
        errors="coerce"
    ).fillna(0)


# ==================================================
# 5. GENRE CLASSIFICATION
# ==================================================

def classify_genre(title):

    title = str(title).lower()

    genre_keywords = {

        "Science Fiction": [
            "science fiction", "sci-fi", "space",
            "alien", "galaxy", "robot", "android",
            "time travel", "star trek", "star wars",
            "mars", "future", "cyberpunk"
        ],

        "Fantasy": [
            "fantasy", "dragon", "wizard", "magic",
            "witch", "kingdom", "fairy", "myth",
            "tolkien", "harry potter"
        ],

        "Romance": [
            "romance", "love story", "lover",
            "romantic"
        ],

        "Mystery": [
            "mystery", "detective", "murder",
            "crime", "sherlock", "thriller"
        ],

        "Horror": [
            "horror", "ghost", "vampire",
            "haunted", "zombie", "terror"
        ],

        "History": [
            "history", "historical", "war",
            "civilization", "biography"
        ],

        "Self Help": [
            "self-help", "self help", "success",
            "motivation", "personal growth",
            "positive thinking", "habits"
        ],

        "Children": [
            "children", "childrens", "bedtime",
            "picture book", "kids"
        ],

        "Education": [
            "textbook", "mathematics", "physics",
            "chemistry", "programming", "computer",
            "engineering"
        ]
    }

    for genre, keywords in genre_keywords.items():

        if any(keyword in title for keyword in keywords):
            return genre

    return "Other"


books_metadata["Genre"] = (
    books_metadata["Book-Title"].apply(classify_genre)
)


# ==================================================
# 6. WEIGHTED RATING
# ==================================================

global_mean = books_metadata.loc[
    books_metadata["Rating_Count"] > 0,
    "Average_Rating"
].mean()

if pd.isna(global_mean):
    global_mean = 0

m = 10

books_metadata["Weighted_Rating"] = (
    (
        books_metadata["Rating_Count"]
        / (books_metadata["Rating_Count"] + m)
    )
    * books_metadata["Average_Rating"]
    +
    (
        m / (books_metadata["Rating_Count"] + m)
    )
    * global_mean
)


# ==================================================
# 7. SEARCHABLE BOOKS
# ==================================================

searchable_books = books_metadata[
    books_metadata["ISBN"].isin(book_to_idx.keys())
].copy()

searchable_books = searchable_books.drop_duplicates(
    subset=["ISBN"]
)


# ==================================================
# 8. SESSION STATE
# ==================================================

if "selected_books" not in st.session_state:
    st.session_state.selected_books = []

if "recommendations" not in st.session_state:
    st.session_state.recommendations = None

if "recommendation_mode" not in st.session_state:
    st.session_state.recommendation_mode = None


# ==================================================
# 9. BOOK COVER IMAGE LOADING
# ==================================================

@st.cache_data(show_spinner=False, ttl=86400)
def get_cover_from_isbn(isbn):

    isbn = str(isbn).strip()

    url = (
        "https://covers.openlibrary.org/b/isbn/"
        + isbn
        + "-M.jpg?default=false"
    )

    try:

        response = requests.get(
            url,
            timeout=12,
            headers={
                "User-Agent": "BookRecommendationSystem/1.0"
            }
        )

        response.raise_for_status()

        image = Image.open(
            BytesIO(response.content)
        ).convert("RGB")

        if image.width < 50 or image.height < 50:
            return None

        return image

    except Exception:
        return None


@st.cache_data(show_spinner=False, ttl=86400)
def get_image_from_url(url):

    if not url:
        return None

    try:

        response = requests.get(
            str(url),
            timeout=10,
            headers={
                "User-Agent": "Mozilla/5.0"
            }
        )

        response.raise_for_status()

        image = Image.open(
            BytesIO(response.content)
        ).convert("RGB")

        if image.width < 50 or image.height < 50:
            return None

        return image

    except Exception:
        return None


def display_book_cover(book):

    isbn = book.get("ISBN")

    # First source: Open Library
    if pd.notna(isbn):

        image = get_cover_from_isbn(isbn)

        if image is not None:

            st.image(
                image,
                width=140
            )

            return

    # Second source: original dataset URLs
    image_columns = [
        "Image-URL-M",
        "Image-URL-L",
        "Image-URL-S"
    ]

    for column in image_columns:

        url = book.get(column)

        if pd.isna(url):
            continue

        image = get_image_from_url(str(url).strip())

        if image is not None:

            st.image(
                image,
                width=140
            )

            return

    # Final fallback
    st.markdown(
        """
        <div style="
            width:140px;
            height:190px;
            background:#f0f0f0;
            border:1px solid #cccccc;
            border-radius:8px;
            display:flex;
            align-items:center;
            justify-content:center;
            text-align:center;
            color:#555555;
            padding:10px;
        ">
            📕<br><br>
            Book Cover Not Available
        </div>
        """,
        unsafe_allow_html=True
    )


# ==================================================
# 10. BOOK TITLE FUNCTION
# ==================================================

def get_book_title(isbn):

    matched = books_metadata[
        books_metadata["ISBN"] == str(isbn)
    ]

    if not matched.empty:

        return str(
            matched.iloc[0]["Book-Title"]
        )

    return str(isbn)


# ==================================================
# 11. COMMON FILTER FUNCTION
# ==================================================

def apply_filters(
    recommendations,
    genre,
    min_rating,
    age_group,
    minimum_rating_count=0
):

    result = recommendations.copy()

    # Minimum rating count
    result = result[
        result["Rating_Count"] >= minimum_rating_count
    ]

    # Genre filter
    if genre != "All Genres":

        result = result[
            result["Genre"] == genre
        ]

    # Minimum overall rating
    result = result[
        result["Average_Rating"] >= min_rating
    ]

    # Age group preference
    if age_group != "All Age Groups":

        age_data = age_book_stats[
            age_book_stats["Age_Group"] == age_group
        ][
            ["ISBN", "Age_Average_Rating", "Age_Rating_Count"]
        ]

        result = result.merge(
            age_data,
            on="ISBN",
            how="left"
        )

        result["Display_Rating"] = (
            result["Age_Average_Rating"]
            .fillna(result["Average_Rating"])
        )

        result["Age_Rating_Count"] = (
            result["Age_Rating_Count"].fillna(0)
        )

    else:

        result["Display_Rating"] = (
            result["Average_Rating"]
        )

    return result


# ==================================================
# 12. POPULAR RECOMMENDATIONS
# ==================================================

def popular_recommendations(
    genre,
    min_rating,
    age_group,
    number_of_books
):

    recommendations = apply_filters(
        books_metadata,
        genre,
        min_rating,
        age_group,
        minimum_rating_count=MIN_POPULAR_RATINGS
    )

    # Rank using weighted rating
    recommendations = recommendations.sort_values(
        by=[
            "Weighted_Rating",
            "Rating_Count"
        ],
        ascending=False
    )

    return recommendations.head(
        number_of_books
    ).reset_index(drop=True)


# ==================================================
# 13. PERSONALIZED RECOMMENDATIONS
# ==================================================

def recommend_books(
    favourite_isbns,
    genre,
    min_rating,
    age_group,
    number_of_books
):

    selected_isbns = {
        str(isbn).strip()
        for isbn in favourite_isbns
    }

    scores = {}

    # Find similar books
    for isbn in selected_isbns:

        if isbn not in book_to_idx:
            continue

        book_index = book_to_idx[isbn]

        if book_index >= len(item_indices):
            continue

        neighbors = item_indices[book_index]
        distances = item_distances[book_index]

        for neighbor_index, distance in zip(
            neighbors,
            distances
        ):

            similar_isbn = idx_to_book.get(
                int(neighbor_index)
            )

            if similar_isbn is None:
                continue

            if similar_isbn in selected_isbns:
                continue

            similarity = max(
                0,
                1 - float(distance)
            )

            scores[similar_isbn] = (
                scores.get(similar_isbn, 0)
                + similarity
            )

    if not scores:
        return pd.DataFrame()

    score_df = pd.DataFrame(
        [
            {
                "ISBN": isbn,
                "Similarity_Score": score
            }
            for isbn, score in scores.items()
        ]
    )

    recommendations = score_df.merge(
        books_metadata,
        on="ISBN",
        how="inner"
    )

    # Apply common filters
    recommendations = apply_filters(
        recommendations,
        genre,
        min_rating,
        age_group,
        minimum_rating_count=MIN_PERSONALIZED_RATINGS
    )

    # Similarity-based ranking
    recommendations = recommendations.sort_values(
        by=[
            "Similarity_Score",
            "Weighted_Rating"
        ],
        ascending=False
    )

    return recommendations.head(
        number_of_books
    ).reset_index(drop=True)


# ==================================================
# 14. DISPLAY RECOMMENDATIONS
# ==================================================

def display_recommendations(recommendations):

    if recommendations.empty:

        st.warning(
            "No books found for your selected preferences. "
            "Try changing the filters or choosing other favourite books."
        )

        return

    st.success(
        f"Found {len(recommendations)} recommended books!"
    )

    for _, book in recommendations.iterrows():

        col1, col2 = st.columns([1, 4])

        with col1:

            display_book_cover(book)

        with col2:

            st.markdown(
                f"### {book.get('Book-Title', 'Unknown Title')}"
            )

            st.write(
                f"**Author:** "
                f"{book.get('Book-Author', 'Unknown')}"
            )

            rating = book.get(
                "Display_Rating",
                book.get("Average_Rating", 0)
            )

            st.write(
                f"**Average Rating:** {rating:.2f}/10"
            )

            st.write(
                f"**Total Ratings:** "
                f"{int(book.get('Rating_Count', 0))}"
            )

            st.write(
                f"**Genre:** "
                f"{book.get('Genre', 'Other')}"
            )

        st.divider()


# ==================================================
# 15. APPLICATION HEADER
# ==================================================

st.title("📚 Book Recommendation System")

st.write(
    "Discover your next favourite book with "
    "popular and personalized recommendations."
)

st.divider()


# ==================================================
# 16. USER PREFERENCES
# Always visible in both modes
# ==================================================

st.subheader("⚙️ Choose Your Preferences")

filter_col1, filter_col2 = st.columns(2)

with filter_col1:

    genre_options = (
        ["All Genres"]
        + sorted(
            books_metadata["Genre"]
            .dropna()
            .unique()
            .tolist()
        )
    )

    genre = st.selectbox(
        "📖 Genre",
        genre_options
    )

    min_rating = st.slider(
        "⭐ Minimum Rating",
        min_value=0.0,
        max_value=10.0,
        value=6.0,
        step=0.5
    )


with filter_col2:

    age_options = [
        "All Age Groups",
        "Under 13",
        "13–17",
        "18–25",
        "26–40",
        "41–60",
        "Above 60"
    ]

    age_group = st.selectbox(
        "👥 Age Group",
        age_options
    )

    number_of_books = st.slider(
        "📚 Number of Recommendations",
        min_value=5,
        max_value=20,
        value=10
    )


st.divider()


# ==================================================
# 17. SEARCH BOOKS AND AUTHORS
# ==================================================

st.subheader("🔍 Find Favourite Books")

st.caption(
    "Search by book title or author. "
    "Adding favourite books is optional."
)

search_query = st.text_input(
    "Search by book title or author",
    placeholder="Example: Harry Potter or J. K. Rowling"
)


if search_query.strip():

    query = search_query.strip()

    title_matches = searchable_books[
        searchable_books["Book-Title"]
        .fillna("")
        .astype(str)
        .str.contains(
            query,
            case=False,
            regex=False
        )
    ]

    author_matches = searchable_books[
        searchable_books["Book-Author"]
        .fillna("")
        .astype(str)
        .str.contains(
            query,
            case=False,
            regex=False
        )
    ]

    search_results = pd.concat(
        [title_matches, author_matches]
    ).drop_duplicates(
        subset=["ISBN"]
    ).head(50)

    if search_results.empty:

        st.info(
            "No matching books found. Try another search."
        )

    else:

        isbn_options = search_results["ISBN"].tolist()

        book_labels = {
            row["ISBN"]: (
                f"{row['Book-Title']} — {row['Book-Author']}"
            )
            for _, row in search_results.iterrows()
        }

        selected_isbn = st.selectbox(
            "Select a book",
            options=isbn_options,
            format_func=lambda isbn: book_labels.get(
                isbn, isbn
            ),
            key="book_search_selection"
        )

        if st.button("➕ Add to Favourite Books"):

            if selected_isbn not in st.session_state.selected_books:

                st.session_state.selected_books.append(
                    selected_isbn
                )

                st.session_state.recommendations = None

                st.success(
                    "Book added to your favourites!"
                )

                st.rerun()

            else:

                st.warning(
                    "This book is already in your favourites."
                )


# ==================================================
# 18. SELECTED FAVOURITE BOOKS
# ==================================================

st.subheader("❤️ Your Favourite Books")

if st.session_state.selected_books:

    for isbn in st.session_state.selected_books:

        col1, col2 = st.columns([5, 1])

        with col1:

            st.write(
                "📖 " + get_book_title(isbn)
            )

        with col2:

            if st.button(
                "❌",
                key=f"remove_{isbn}"
            ):

                st.session_state.selected_books.remove(
                    isbn
                )

                st.session_state.recommendations = None

                st.rerun()

    if st.button("🗑️ Clear All Favourite Books"):

        st.session_state.selected_books = []
        st.session_state.recommendations = None

        st.rerun()

else:

    st.info(
        "No favourite books selected. "
        "You can still get popular recommendations."
    )


st.divider()


# ==================================================
# 19. RECOMMENDATION BUTTON
# ==================================================

if st.button(
    "🎯 Recommend Books",
    type="primary",
    use_container_width=True
):

    if st.session_state.selected_books:

        st.session_state.recommendation_mode = (
            "personalized"
        )

        st.session_state.recommendations = recommend_books(
            st.session_state.selected_books,
            genre,
            min_rating,
            age_group,
            number_of_books
        )

    else:

        st.session_state.recommendation_mode = "popular"

        st.session_state.recommendations = (
            popular_recommendations(
                genre,
                min_rating,
                age_group,
                number_of_books
            )
        )


# ==================================================
# 20. RESULTS
# ==================================================

if st.session_state.recommendations is not None:

    if st.session_state.recommendation_mode == "personalized":

        st.subheader(
            "📚 Personalized Recommendations"
        )

        st.caption(
            "Based on your favourite books using "
            "Item-Based Collaborative Filtering."
        )

    else:

        st.subheader(
            "🔥 Popular Book Recommendations"
        )

        st.caption(
            "Popular and highly rated books based on your preferences."
        )

    display_recommendations(
        st.session_state.recommendations
    )


# ==================================================
# 21. FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div style="
        text-align:center;
        padding:20px 10px;
        color:gray;
    ">
        <h3>📚 Book Recommendation System</h3>
        <p>Powered by Item-Based Collaborative Filtering</p>
        <p>Discover books that match your interests.</p>
    </div>
    """,
    unsafe_allow_html=True
)
