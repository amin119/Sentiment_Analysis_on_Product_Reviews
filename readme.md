# Sentiment Analysis on Product Reviews

This project analyzes the sentiment of product reviews using Python and modern NLP tools.

## Features

- Predicts if a product review is positive, negative, or neutral.
- Cleans and preprocesses text data.
- Uses machine learning or transformer models for sentiment analysis.
- Optional emotion detection.
- Streamlit dashboard for easy use.

## Technologies

- Python 3.x
- pandas, numpy
- scikit-learn
- nltk
- matplotlib, seaborn
- transformers (Hugging Face)
- Streamlit

## Project Structure

```
project_root/
│
├── src/
│   ├── __init__.py
│   ├── dashboard.py
│   ├── model.py
│   └── ...
├── data/
├── requirements.txt
└── README.md
```

## Getting Started

1. Clone the repository:
    ```
    git clone <repo-url>
    cd Sentiment_Analysis_on_Product_Reviews
    ```

2. Create and activate a virtual environment:
    ```
    python -m venv .venv
    .venv\Scripts\activate      # On Windows
    source .venv/bin/activate  # On Mac/Linux
    ```

3. Install dependencies:
    ```
    pip install -r requirements.txt
    ```

4. Run the dashboard:
    ```
    streamlit run src/dashboard.py
    ```

5. Open your browser at [http://localhost:8501](http://localhost:8501)

## Usage

- Upload or paste product reviews.
- View sentiment predictions and optional emotion analysis.
- See results in simple plots.

## Data

You can use IMDb reviews, Amazon product reviews, or your own dataset.

## Notes

- To save space, uninstall any packages or tools you do not need.
- Keep the NVIDIA Graphics Driver and CUDA Runtime if you use GPU features.

This project is for learning and demonstration purposes.