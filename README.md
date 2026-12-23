# AI312 Smart Library: book recommendation coursework

Three scripts for **AI312 Computational Intelligence**, built around one
question: how does a system decide which book to recommend to a reader?

1. A **fuzzy inference system** scores a book from three vague reader signals.
2. A **genetic algorithm** searches a two-variable function to show the
   optimisation machinery the other two rely on.
3. A **neural network** predicts the rating the fuzzy system needs as an input,
   for books that nobody has rated yet.

## Files

| File | What it does | Needs |
| --- | --- | --- |
| `fuzzy_book_recommender.py` | Mamdani fuzzy system, 3 inputs → one recommendation score | NumPy |
| `genetic_algorithm_minimizer.py` | Genetic algorithm minimising `x² + y²` | Matplotlib |
| `ann_book_rating.py` | Multi-layer perceptron predicting a book's average rating | NumPy, pandas, Matplotlib, scikit-learn |
| `books.csv` | The book catalogue the ANN script trains on | none |

Install everything at once:

```
pip install numpy pandas matplotlib scikit-learn
```

## 1. Fuzzy book recommender

`python fuzzy_book_recommender.py`

A Mamdani fuzzy inference system that answers "how good is this book for this
reader?" on a 0–100 scale, then turns the score into a word: Low, Medium or
High.

| Input | Range | Meaning |
| --- | --- | --- |
| Interest match | 0–10 | How closely the book's topic matches what the reader likes |
| Book rating | 0–5 | The book's average reader rating |
| Reading level match | 0–10 | How well the book's difficulty suits the reader |

Each input is split into three fuzzy sets with trapezoid membership functions
(triangles where the shoulders meet). Eleven rules combine them, the output sets
are aggregated, and the score is the centroid of the aggregated shape.

Running the script prints the seven test cases worked through in the report:
interest, rating and level go in, a score and a Low/Medium/High label come out.
The membership-function and aggregation plots are at the bottom of the file,
commented out, because they need Matplotlib and open a window.

## 2. Genetic algorithm

`python genetic_algorithm_minimizer.py`

Minimises `f(x, y) = x² + y²` over the square −10 to 10 on both axes. The
function is a bowl with a single minimum at the origin, so a correct search
walks the population towards `(0, 0)`.

- **Population:** 50 random points in [−10, 10]².
- **Selection:** the best 10 individuals survive each generation.
- **Crossover:** a child sits at the midpoint of two random parents.
- **Mutation:** each coordinate has a 10% chance of shifting by up to ±1.
- **Bounds:** every child is clamped back into [−10, 10].
- **Stopping rule:** 100 generations.

The script prints the best point and its fitness, then plots the best fitness
per generation so the convergence is visible. A typical run:

```
Best Solution:
X = 0.0000120
Y = 0.0003504
Minimum Fitness = 1.2296e-07
```

Results vary between runs because the initial population is random.

## 3. Neural network for book ratings

`python ann_book_rating.py` (with `books.csv` in the same folder)

The fuzzy system needs a book's average rating as one of its inputs, but a newly
published book has no rating yet. This script trains an `MLPRegressor` to
predict that rating from information that exists before anyone rates the book:

- the author's mean rating on their **other** books (leave-one-out, so a book
  never helps predict itself)
- how many books that author has
- the book's popularity (number of ratings)
- original publication year
- number of editions
- title length

Two hidden layers (64, 32), ReLU, Adam, learning rate 0.0001, early stopping,
features standardised with `StandardScaler`. Tested on 2,000 books never seen
during training:

| Model | R² | MAE | RMSE |
| --- | --- | --- | --- |
| Baseline (predict the mean) | −0.001 | 0.197 | 0.248 |
| Linear regression | 0.683 | 0.093 | 0.139 |
| MLPRegressor (64, 32) | 0.686 | 0.098 | 0.139 |

Without the author features R² falls to 0.167 and MAE rises to 0.180, so the
author's track record carries most of the signal. A second experiment sorts
books into low/medium/high rating tiers with an `MLPClassifier` and reaches
75.1% accuracy against 73.9% for multinomial logistic regression.

The script writes its figures and a `metrics.json` with all the numbers above
into the working directory.

## Dataset

`books.csv` is the books table from
[goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k): 10,000 books with
their Goodreads average rating, rating count, author and publication details.
It is included here so the ANN script runs without a download.
