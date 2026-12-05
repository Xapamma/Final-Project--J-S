# Project Report: Machine Learning for Transaction Categorization

**Team:** Savanna McLelland & Jillian Baker  
**Route:** C – Build a dataset  
**Repository:** [README](README.md) (setup and run instructions)

## Why we chose this project

We chose this project because we thought it might be useful in our own lives. College is a time where budgeting is essential and knowing what you spend your money on is crucial. Because banks categorize spending very broadly, we wanted to see if we could make a model that learned our personalized way of spending. Because we are creatures of habit, we assume it would be pretty simple to train a model on our own transactions. We wanted to take the project one step further to see if one model could work on two different people and spending styles.

## What we planned and what we did

Savanna compiled her bank exports across debit and credit accounts, cleaned the export and manually assigned each purchase to categories and subcategories ([category guide](docs/CATEGORY_GUIDE.md), [processing code](ml/bank_statment_processor.py)). Jillian compiled her bank exports across her credit account and followed the same process: cleaning, manually assigned purchases to categories and subcategories.

For our [first result](results/first_result_nov05.md) ([write-up](docs/data_and_reference_result.md), [code](ml/first_result.py)) we tested 3 different models (Embedding KNN, TF-IDF KNN, and Most-Common baseline) on within person data using 5-fold cross-validation and cross person using one person's data as training and the other as a test. For the within person tests, we grouped the folds by exact transaction description, so every row with the same description landed in the same fold. This kept identical descriptions from appearing in both the training and test data, which prevented data leakage: a model could not score well just by memorizing descriptions it had already seen. From this we found that the cross person test was limited by the kinds of transactions in Jillian's data, not just the amount. Her credit card data had no Housing & Bills, Savings & Investments, or Gifts & Donations transactions, which made up 19% of Savanna's data, so a model trained on Jillian's data had never seen those categories. To fix this, Jillian added her checking/debit account.

We made sure to do a data quality check following the addition of Jillian's debit statements ([Jillian's report](results/data_quality_jillian_nov12.md), [Savanna's report](results/data_quality_savanna.md), [code](ml/quality_checks.py)). This gave us a better insight into what kinds of transactions we each had individually, allowing us to see if certain cross person tests did better or worse due to the excess or lack of data.

For our [final comparison](results/final_results_nov19.md) we included two additional models, random forest and neural network ([scores](results/tables/tuned_comparison_nov19_scores.csv), [code](ml/model_comparison.py)). We also tuned each model's settings with nested cross-validation and oversampled rare categories during training, so the models saw more examples of the small categories. Tuning and oversampling raised the best macro F1 score on Jillian's data from 0.385 to 0.623. Macro F1 is the F1 score or the balance of precision and recall, calculated for each category separately and then averaged, so small categories count as much as large ones.

While looking at what the models often got wrong ([working investigation](docs/working_investigation.md), [error details](results/first_result_nov12.md)), it seemed to be concentrated on places where you can purchase many different kinds of things. For example, at the gas station we might only buy gas, while other times we may be buying only food. From this observation we decided to include a couple extra factors in the models to see if they affected macro F1 scores ([feature comparison table](results/tables/feature_ablation_scores.csv), [figure](results/media/feature_amount_effect.svg), [code](ml/feature_ablation.py)). We found that adding amount as well as separately adding type helped most models across within person tests except the random forest for Savanna. We didn't find this to hold as well for cross person tests. Alternatively, for the within person test, adding account made macro F1 scores worse for most models and actually helped scores for most models on the cross person test, although those improvements were very small (0.001 to 0.043). We found different results for each addition depending on who was training vs test.

## Final outcomes

A model trained on one person's results can't reliably predict transaction categories for another person based off what we found from our testing ([cross-person table](results/tables/tuned_comparison_nov19_cross_person.csv), [evidence and interpretation](docs/evidence-and-interpretation.md)). In terms of within person tests, the best model depends on the person. For Savanna the most accurate model was the neural network and for Jillian it was the TF-IDF KNN ([macro F1 figure](results/media/macro_f1_comparison.svg), [accuracy figure](results/media/accuracy_comparison.svg)).

For both of our models I think we would've had to spend a lot more time fine-tuning the within person models. Generic descriptions and a variety of purchases from the same merchant led to limited accuracy.

## What we learned and would do next

**Jillian**
The project taught me that data quality and understanding what data you start off with is very important. If we hadn't known what our main categories were we would probably overestimate the results of our model. For example, Food & Dining makes up 53% of my transactions, so a model that guesses Food & Dining every time is already 53% accurate without learning anything. That is why we compared every model to a most-common baseline and reported macro F1 alongside accuracy.

If I had more time, I would create a script that would take a description, look up information about the merchant, and try to identify the item based on the price provided on a website or menu. From my perspective, I was hoping this project would help with budgeting. Merchants and categories only tell half the story of where your budget is being spent. I think what we missed out on most was in **what** was actually bought.

**Savanna**

## Reproduction, contributions, and sources

### Reproduction

Our raw bank statements and labeled transactions are private and are not committed to this repository. The [README](README.md) has the setup steps and the exact commands that produced our results, tables, and figures. [SETUP.md](SETUP.md) explains how to prepare and label your own bank exports with the [category guide](docs/CATEGORY_GUIDE.md) so you can run the same pipeline.

### Contributions

- **Savanna McLelland:**
- **Jillian Baker:** exported and labeled her Bank of America credit card and checking transactions; added Bank of America support to the processor; wrote the data quality checks ([`ml/quality_checks.py`](ml/quality_checks.py)); built the first baseline and KNN result with description-grouped cross-validation ([`ml/first_result.py`](ml/first_result.py)); led the error analysis in the [working investigation](docs/working_investigation.md); worked on the result figures; and helped write results throughout the process.
- **Both:** reviewed each other's transaction labels for consistency, reviewed each other's code and write-ups, and wrote this report.

### Sources

- **Data:** our own bank statement exports, labeled by hand. No outside dataset was used.
- **Starting code:** [Streamlit-Budget-Dashboard](https://github.com/Xapamma/Streamlit-Budget-Dashboard), whose import approach we built on. We replaced its rule-based categorization with our own labeling and ML pipeline.
- **Pretrained model:** [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) through the [sentence-transformers](https://www.sbert.net/) library (Reimers & Gurevych, 2019, _Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks_).
- **Packages:** [scikit-learn](https://scikit-learn.org/) (Pedregosa et al., 2011) for TF-IDF, KNN, random forest, the MLP neural network, and grouped cross-validation; [pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/), and [SciPy](https://scipy.org/) for data handling; [Streamlit](https://streamlit.io/) and [Altair](https://altair-viz.github.io/) for the labeling app and charts; [RapidFuzz](https://github.com/rapidfuzz/RapidFuzz) for text matching; and [uv](https://docs.astral.sh/uv/) for the environment.
- **AI assistance:** We used AI tools to help write and debug code and to polish our writing. We checked AI-assisted code and claims against our data, tests, and result files.
