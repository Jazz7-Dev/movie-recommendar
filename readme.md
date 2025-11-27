# 🎬 AI-Powered Movie Recommender

A sophisticated Movie Recommendation Engine that blends classic Content-Based Filtering with the power of **OpenAI's GPT-4o**. This application goes beyond simple matching—it understands natural language, filters actor filmographies by genre, and serves results in a custom-styled, responsive interface.

## ✨ Key Features

- **🧠 AI Smart Search:** detailed natural language queries like _"Mind-bending movies that make you think"_ or _"Scary movies from the 90s"_ are interpreted instantly to find the perfect match.
- **⭐ Smart Actor Lookup:** Search for an actor's specific work with context filters (e.g., _"Tom Cruise action movies"_ vs. _"Tom Cruise drama"_).
- **📊 Advanced Similarity:** Uses **Cosine Similarity** & **Bag-of-Words** (Tags, Genres, Cast, Directors, Keywords) to calculate precise match percentages.
- **🎨 Custom UI:** Features a unique dark-themed design with dynamic background posters, glassmorphism effects, and custom typography (**UnifrakturMaguntia** & **Iceberg**).
- **⚡ High Performance:** Implements asynchronous API fetching (`aiohttp`) for lightning-fast poster and cast details loading.

## 🛠️ Tech Stack

- **Frontend:** Streamlit (Custom CSS & Layouts)
- **Backend Logic:** Python, Pandas, Scikit-Learn
- **AI/NLP:** OpenAI API (GPT-4o), NLTK (Stemming & Vectorization)
- **Data:** TMDB 5000 Movies Dataset

## 🚀 Installation Guide

Follow these steps to set up the project locally:

1.  **Clone the Repository:**

    ```bash
    git clone [https://github.com/tanishq2520/Movie_recommender.git](https://github.com/tanishq2520/Movie_recommender.git)
    cd Movie_recommender
    ```

2.  **Create a Virtual Environment (Optional but Recommended):**

    ```bash
    python -m venv venv
    # Windows
    venv\Scripts\activate
    # Mac/Linux
    source venv/bin/activate
    ```

3.  **Install Dependencies:**

    ```bash
    pip install -r requirements.txt
    ```

4.  **🔑 Set up API Keys:**

    - Create a file named `.env` in the root directory.
    - Add your OpenAI API key inside:
      ```env
      OPENAI_API_KEY=your_sk_key_here
      ```

5.  **Run the Application:**
    ```bash
    streamlit run main.py
    ```

> **Note:** The first run may take 1-3 minutes as the system builds the internal similarity matrices and actor index. Subsequent runs will be instant.

## 📸 Screenshots

- **Home Page:** Sleek, grid-based layout with "Match %" badges.
- **Details View:** High-quality background posters with cast bios and "Why this movie?" context.

## 🤝 Contributing

Contributions are welcome! Feel free to submit a Pull Request.
