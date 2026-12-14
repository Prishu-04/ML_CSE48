# Machine Learning (ML_CSE48)

This is where I keep my Machine Learning class work: my notes, the code I write while learning, and the tasks I'm given. I try things out step by step, so I can understand what happens behind the library functions too.

## What I've done so far (Week 1)

**Understanding the basics** :
I wrote notes on how a machine learns, data labelling, Python libraries and file handling, a bit of calculus, and how data is split into train, validation and test sets.

**Classifying Iris flowers** : I trained a Logistic Regression model that looks at a flower's sepal and petal measurements and predicts its species. I then checked how well it did using accuracy, a confusion matrix and a classification report.

**Linear Regression by hand** 
* Instead of using a ready-made model, I used the least squares formulas to find the best-fit line for a small dataset, then plotted the line over the points.

**Multiple Linear Regression with matrices** 
* Here I had three inputs instead of one. I calculated the weights myself with NumPy using `W = (XᵀX)⁻¹ XᵀY`.

**Exploring wine quality** I took a wine dataset and got to know it before doing any modelling:
TASK :
- checked for missing values and removed duplicate rows
- made the number columns a consistent data type
- looked for outliers in alcohol content
- drew histograms, a correlation heatmap, a count plot and a scatter plot

## Tools I used

Python, NumPy, Pandas, Matplotlib, Seaborn, scikit-learn and Jupyter Notebook.
