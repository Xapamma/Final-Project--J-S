# Project Report: Machine Learning for Transaction Categorization

**Team:** Savanna McLelland & Jillian Baker  
**Route:** C – Build a dataset  
**Repository:** [README](README.md) (setup and run instructions)

## Motivation and Project Path

### Questions and Motivation

For our machine learning questions, we sought to answer the following: After cleaning and combining our personal bank statements into one dataset, which machine learning techniques most accurately categorize the transactions into main categories? And can a model trained on one person’s bank statements correctly categorize the statements of another?

We chose these questions because we thought it might be useful in our own lives. College is a time when budgeting is essential and knowing what you spend your money on is crucial. Because banks categorize spending very broadly, we wanted to see if we could make a model that learned our personalized way of spending. Because we are creatures of habit, we assume it would be pretty simple to train a model on our own transactions. We wanted to take the project one step further to see if one model could work on two different people and spending styles.

### Data and Context
To test these questions, we had both people in this study, Jillian and Savanna, gather all their bank statement CSVs. Jillian put her files in the data folder of this repo and ran the [bank_statement_processor.py](ml/bank_statment_processor.py) file to clean and normalize each transaction in all the bank statement CSVs to a consistent format ([see how here](SETUP.md#3-script-pipeline-reproducible-run)). This consistent format included the following features: `date` for the transaction date, `description` for the original bank text, `type` for debit or credit, `amount` signed negative for spending and positive for income, `bank` and `account` identified by the source, and sub and main category fields left blank until labeled by hand. An observation is represented by a transaction containing values for all eight of these features. Savanna did the same process for her bank transactions by using the connected Streamlit app ([see how here](SETUP.md#4-streamlit-app-interactive-labeling)). Afterwards, each person labeled the main and sub category of each transaction by hand in the resulting combined transaction CSV file separated by person according to the [category guide](docs/CATEGORY_GUIDE.md). Later, this file was reviewed to be sure that similar transactions were similarly labeled between people. These files were used to do all our comparisons and to train, test, and validate all the machine learning approaches we tried for categorizing each transaction.

These cleaned transaction CSV files are not included in our project as they contain sensitive financial information. However, we verified the quality of the data collected on each CSV respectively, including updating Jillian's after the addition of an additional debit statement ([code](ml/quality_checks.py), [Jillian's report](results/data_quality_jillian.md), [Jillian's updated report](results/data_quality_jillian_nov12.md),  [Savanna's report](results/data_quality_savanna.md)). This gave us better insight into what kinds of transactions we each had individually, allowing us to see if certain cross person tests did better or worse due to the excess or lack of data.

### Project Path and ML Approach

After obtaining our unique datasets, we filled out our [project plan](docs/project-plan.md) to lay out how we'd approach our project to answer our research questions. From there, we got our [first results](results/first_result_nov05.md) ([scores](results/first_result_nov05.md), [write-up](docs/data_and_reference_result.md), [code](ml/first_result.py))
by testing 3 different models (Embedding KNN, TF-IDF KNN, and Most-Common baseline) on within person data using 5-fold cross-validation and across people using one person's data as training and the other as a test. For the within person tests, we grouped the folds by exact transaction description, so every row with the same description landed in the same fold. This kept identical descriptions from appearing in both the training and test data, which prevented data leakage: a model could not score well just by memorizing descriptions it had already seen. From this, we found that the cross person test was limited by the kinds of transactions in Jillian's data, not just the amount feature. Her credit card data had no Housing & Bills, Savings & Investments, or Gifts & Donations transactions, which made up 19% of Savanna's data, so a model trained on Jillian's data had never seen those categories. To fix this, Jillian added her checking/debit account ([scores](results/first_result_nov12.md), [write-up](docs/working_investigation.md)).

After we felt confident in our methods used to obtain the first results, we branched out to test other common machine learning methods like random forests and artificial neural networks to see which methods produced the highest scores for transaction categorization from within-person training and training across individuals ([final results](results/final_results_nov19.md), [write-up](docs/evidence-and-interpretation.md), [code](ml/model_comparison.py), [scores](results/tables/tuned_comparison_nov19_scores.csv)). We tuned each model's settings with nested cross-validation and oversampled rare categories during training, so the models saw more examples of the small categories. Tuning and oversampling raised the best macro F1 score on Jillian's data from 0.385 to 0.623. Macro F1 is the F1 score, or the balance of precision and recall, calculated for each category separately and then averaged, so small categories count as much as large ones.

While looking at what the models often got wrong ([working investigation](docs/working_investigation.md), [error details](results/first_result_nov12.md)), we found that the errors seemed to be concentrated on places where you can purchase many different kinds of things. For example, at the gas station, we might only buy gas, while other times we may be only buying food. From this observation, we decided to include a couple extra factors in the models to see if they affected macro F1 scores ([feature comparison table](results/tables/feature_ablation_scores.csv), [figure](results/media/feature_amount_effect.svg), [code](ml/feature_ablation.py)). We found that adding amount as well as separately adding type helped most models across within person tests except the random forest for Savanna. We didn't find this to hold as well for cross person tests. Alternatively, for the within person test, adding account made macro F1 scores worse for most models and actually helped scores for most models on the cross person test, although those improvements were very small (0.001 to 0.043). We found different results for each addition depending on who was used to train vs test.

## Challenges and Decisions

### Challenges and responses

Throughout this project, we ran into several challenges that caused us to change direction. One challenge was uneven data coverage. Jillian's initial dataset contained only credit-card transactions, so it lacked categories such as Housing & Bills and Savings & Investments. This made it hard to evaluate whether a model trained on her data could categorize Savanna's transactions. To answer this issue, Jillian added checking-account data and we each reviewed the other's transaction category labels to be sure they matched how the other also labeled their data according to the [categorization guide](docs/CATEGORY_GUIDE.md). 

Another challenge was ambiguous transaction descriptions. The same merchant for fuel could appear for other kinds of purchases like snacks. Or there would be generic bank transactions where it was hard to tell if it was a meaningful transaction or a transfer that wouldn't provide financial understanding and would detract from the purpose of studying bank statements. To combat these issues, we dropped several agreed-upon transfer transaction types and tested adding in other features like `amount` or `type`. Amount improved within-person macro F1 in seven of eight fixed-setting comparisons, but its effect across people was less consistent. Some descriptions simply did not contain enough information to identify the purchase reliably. See the [feature comparison](results/final_results_nov19.md#1-do-extra-features-help-within-each-person).

### Decisions and reasoning

When we originally framed our research question, we wanted to find the machine learning methods with the highest accuracies. However, after deciding to use the most common category as our prediction for the baseline and seeing how competitive that was with the other ML models, we opted to focus more on the F1 score as a measure of a better machine learning model for predicting transaction categories that was more accurate for the minor categories as well. We also originally wanted to test the ability to predict subcategories as well as main categories. However, as we explored the first results, we learned that we needed to tune our models well, understand what features were actually important, and test going both directions for across-person results. We hadn't anticipated so many extra steps; therefore, we didn't have the time to pursue both sub and main categories and rescoped our research question to look only at the main category predictions.

## Outcomes and Evidence

### Evaluation

We evaluated our models using accuracy and macro F1, with the latter being a more important score to us for predictability as it weighs each category equally and helps us better understand how the model performs on minor categories. For within-person evaluation, we used five-fold cross-validation, grouping identical descriptions into the same fold to reduce leakage from memorized descriptions. We also tested cross-person transfer by training on one person's transactions and testing on the other's, then reversing the roles. The baseline we used was a prediction of the most common category. 

### Results and Supporting Evidence

A model trained on one person's results can't reliably predict transaction categories for another person based off what we found from our testing ([cross-person table](results/tables/tuned_comparison_nov19_cross_person.csv), [evidence and interpretation](docs/evidence-and-interpretation.md)). In terms of within person tests, the best model depends on the person. For Savanna, the most accurate model was the neural network, and for Jillian, it was the TF-IDF KNN ([macro F1 figure](results/media/macro_f1_comparison.svg), [accuracy figure](results/media/accuracy_comparison.svg)).

For both of our models, I think we would've had to spend a lot more time fine-tuning the within person models. Generic descriptions and a variety of purchases from the same merchant led to limited accuracy.

### Route-specific Evidence

We combined and standardized our personal bank exports into two labeled datasets: 998 transactions for Savanna and 580 for Jillian. We removed internal transfers, reviewed possible duplicates, and checked for missing values and gaps in coverage. The quality reports found no missing values in the reported fields and no empty months; they flagged one possible duplicate for Jillian and 77 for Savanna, which may include legitimate repeat purchases. We used the labeled transactions to compare models within each person and across people. The results suggest that models can learn a person’s main categories, but cross-person performance was less reliable. 

### Interpretation and Limitations

Since the results of this study only come from two people with different accounts and category coverage, they do not establish how well the models would generalize to other users or the average person. Because we did not evaluate subcategories or train on the combined dataset, the results cannot tell us how well either approach would work.

## Reflection, Clarity, and Credit

### Learning and Clarity

**Jillian**
The project taught me that data quality and understanding what data you start off with are very important. If we hadn't known what our main categories were, we would probably overestimate the results of our model. For example, Food & Dining makes up 53% of my transactions, so a model that guesses Food & Dining every time is already 53% accurate without learning anything. That is why we compared every model to a most-common baseline and reported macro F1 alongside accuracy.

If I had more time, I would create a script that would take a description, look up information about the merchant, and try to identify the item based on the price provided on a website or menu. From my perspective, I was hoping this project would help with budgeting. Merchants and categories only tell half the story of where your budget is being spent. I think what we missed out on most was in **what** was actually bought.

**Savanna**
From this project, I learned how brutal it is to work with minority classes that have too few examples for models to learn reliably. Perhaps we had too many category options or too little transaction data. Testing different category groupings might have helped us understand which distinctions the models could learn effectively. It also makes sense that our models may not generalize well to other people, since our data came from only two people with limited transaction histories. I’m reminded of the classic statistical principles of adequate sample size, random sampling, and representativeness. Reliable conclusions require enough data and a sample that reflects the population we want to make predictions about. Collecting more transactions from the same two people could help the models learn their habits, but it would not necessarily make the models useful for others. A sensible next step would be to decide the scope of this project better. If meant for more fellow college students, we'd need to collect data from a larger, more diverse group and evaluate the models on people whose transactions were not used during training. If for personal use, we should plug in more personal historical data for the models to train on to increase the sizes of all categories to avoid the minor category issues.

## Reproduction, contributions, and sources

### Reproduction

Our raw bank statements and labeled transactions are private and are not committed to this repository. The [README](README.md) has the setup steps and the exact commands that produced our results, tables, and figures. [SETUP.md](SETUP.md) explains how to prepare and label your own bank exports with the [category guide](docs/CATEGORY_GUIDE.md) so you can run the same pipeline.

### Contributions

- **Savanna McLelland:** built the foundation for the project that provided the starting Streamlit app and bank statement processor; exported and labeled her bank transactions; wrote the [category guide](docs/CATEGORY_GUIDE.md); added text embeddings to the first-result analysis; led writing the [evidence and interpretation report](docs/evidence-and-interpretation.md), the reproducibility checkpoint in the [README](README.md), and the [setup guide](SETUP.md); and helped write results throughout the process.
- **Jillian Baker:** exported and labeled her Bank of America credit card and checking transactions; added Bank of America support to the processor; wrote the data quality checks ([`ml/quality_checks.py`](ml/quality_checks.py)); built the first baseline and KNN result with description-grouped cross-validation ([`ml/first_result.py`](ml/first_result.py)); led the error analysis in the [working investigation](docs/working_investigation.md); worked on the result figures; and helped write results throughout the process.
- **Both:** reviewed each other's transaction labels for consistency, reviewed each other's code and write-ups, and wrote this report.

### Sources

- **Data:** our own bank statement exports, labeled by hand. No outside dataset was used.
- **Starting code:** [Streamlit-Budget-Dashboard](https://github.com/Xapamma/Streamlit-Budget-Dashboard), whose import approach we built on. We replaced its rule-based categorization with our own labeling and ML pipeline.
- **Pretrained model:** [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) through the [sentence-transformers](https://www.sbert.net/) library (Reimers & Gurevych, 2019, _Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks_).
- **Packages:** [scikit-learn](https://scikit-learn.org/) (Pedregosa et al., 2011) for TF-IDF, KNN, random forest, the MLP neural network, and grouped cross-validation; [pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/), and [SciPy](https://scipy.org/) for data handling; [Streamlit](https://streamlit.io/) and [Altair](https://altair-viz.github.io/) for the labeling app and charts; [RapidFuzz](https://github.com/rapidfuzz/RapidFuzz) for text matching; and [uv](https://docs.astral.sh/uv/) for the environment.
- **AI assistance:** We used AI tools to help write and debug code and to polish our writing. We checked AI-assisted code and claims against our data, tests, and result files.
