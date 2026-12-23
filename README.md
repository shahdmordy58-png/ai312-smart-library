# AI312 Smart Library Coursework

This repository contains three course scripts about book recommendation: fuzzy scoring, a genetic algorithm example, and neural-network rating prediction.

## Files

- `fuzzy_book_recommender.py` implements a Mamdani fuzzy system that scores books from interest, rating, and reading-level inputs.
- `genetic_algorithm_minimizer.py` uses a genetic algorithm to minimize `x^2 + y^2`.
- `ann_book_rating.py` predicts book ratings with an MLP regressor and compares a rating-tier classifier.
- `books.csv` is the book catalogue used by the ANN script. It comes from the public [goodbooks-10k dataset](https://github.com/zygmuntz/goodbooks-10k).

The ANN script expects `books.csv` in the same folder. Its Python dependencies are NumPy, pandas, Matplotlib, and scikit-learn.
