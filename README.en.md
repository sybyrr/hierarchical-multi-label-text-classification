# Hierarchical Multi-Label Text Classification

[![English](https://img.shields.io/badge/Language-English-blue)](README.en.md)
[![Korean](https://img.shields.io/badge/Language-Korean-red)](README.md)

This project classifies Amazon product reviews into 531 classes without any ground-truth labels.
It began as the final project ([Kaggle](https://www.kaggle.com/competitions/big-data-analysis-final-project)) for DATA304 Big Data Analysis at Korea University. After the deadline, I revisited the problem and rebuilt the whole pipeline from scratch.

## Task

<img src="assets/task.en.png" width="820" alt="Example of classifying a review into classes of the taxonomy">

- **Hierarchical:** The classes form a taxonomy of parent–child relations. It starts from 6 top-level classes and is mostly three levels deep.
- **Multi-label:** Each review has 2–3 classes. They lie on a single **path** that runs down the taxonomy from the top level.

The course provided the following. No classification code was given.

| Provided | Details |
|---|---|
| Product reviews | 29,487 train and 19,658 test reviews. **The train reviews have no labels either** |
| Class names | 531 (e.g., `pet supplies`, `dogs`, `food`) |
| Taxonomy | Parent–child relations between classes |
| Class keywords | 10 related terms per class, generated with GPT (e.g., `dogs` → dog food, dog toys, dog grooming, …) |
| LLM access | Up to 1,000 calls to GPT-4o mini or a free LLM |

No other data is allowed, and pretrained models must not have been fine-tuned on Amazon data. Using the unlabeled test reviews for training is allowed.

## Results

| Model | Kaggle Public | Kaggle Private |
|---|:---:|:---:|
| Model submitted at the course deadline | 0.366 | 0.360 |
| Leaderboard 1st place at the course deadline | 0.736 | 0.733 |
| **Rebuilt model (final)** | **0.745** | **0.745** |

The rebuilt model consists of four steps. The scores after each step are:

| Step | What it does | Kaggle Public | Kaggle Private |
|:---:|---|:---:|:---:|
| 1 | Creates an initial label for each review with a pretrained model | 0.604 | 0.615 |
| 2 | Collects more text about each class and reassigns the labels | 0.706 | 0.708 |
| 3 | Improves the labels while training models | 0.743 | 0.744 |
| 4 | Trains the final classifier on the improved labels | **0.745** | **0.745** |

- **Metric (Samples F1):** The F1 score is computed for each review and averaged over all reviews. For one review, F1 is `2 × correct classes ÷ (predicted classes + true classes)`. If a review with the true classes `pet supplies`, `dogs`, and `food` is predicted as `pet supplies`, `dogs`, and `toys`, its score is 2 × 2 ÷ (3 + 3) = 0.67.
- **Leaderboard:** The final model scores higher than the 1st place at the course deadline. It was submitted after the deadline, so it does not appear in the official ranking. The Public and Private scores are each computed on roughly half of the test reviews.

<details>
<summary><b>Comparison with papers</b></summary>
<br>

Scores of two papers on the same dataset (Amazon-531). All values are Samples F1 on the full test set.

| Method | Reviews used for training | Samples F1 |
|---|---|:---:|
| TaxoClass (NAACL 2021) | train | 0.593 |
| TELEClass (WWW 2025) | train | 0.648 |
| This project (Step 3 with 1 round) | train | 0.729 |
| This project (final model) | train + test | 0.745 |

- The papers use different models and different given information, so this is not a comparison under equal conditions. The paper scores are taken from the TELEClass paper.
- The scores of this project were computed with [publicly available labels](https://github.com/yzhan238/TELEClass) after the final model was fixed. The labels were not used to train or select the final model.

</details>

## Key Challenges

- **No training labels and no validation set:** The model has to distinguish 531 classes, but not a single review is labeled. The training labels must be created first, and there is no data to check how accurate they are.
- **Ambiguous ground truth:** The true classes are Amazon's own product categories, not labels assigned by reading the reviews. The review text alone is therefore sometimes not enough to tell the answer. For example, 17% of the test reviews labeled `cats` mention only dogs, not cats.
- **Propagation of label errors:** Labels created by a model (pseudo-labels) contain errors, and a model trained on them learns the errors too. When such a model predicted the labels of its own training reviews again, 95% stayed the same. Repeating training and prediction on the same reviews can hardly correct the errors.

## Method

With no ground truth available, the pipeline **creates labels, corrects them, and then trains a classifier on them**. The label of a review is chosen from the 511 paths of the taxonomy. The numbers on the right of the figure are the scores after each step.

<img src="assets/method.en.png" width="820" alt="The full pipeline in four steps">

### Step 1. Create initial labels with a pretrained NLI model

An already trained language model is asked whether a review and a class match, which gives the first labels.

- **NLI (Natural Language Inference):** The task of deciding whether one sentence is true given that another is true. A model trained for this task can answer questions such as "Is this review about dog food?" without further training.
- **Choosing a label:** DeBERTa receives the review and a sentence such as "this product is about dogs, specifically food." and returns a probability for each class. The probabilities of the classes on a path are multiplied, and the path with the largest product is chosen.

### Step 2. Reassign labels with class embeddings

The model in Step 1 sees only the names of a class and its parent. This step collects more text about each class and decides the labels again.

- **Class embedding:** Three kinds of text are collected for each class, and their embeddings from E5, a sentence embedding model, are averaged.
  - Class name and keywords
  - Reviews assigned to the class in Step 1
  - Example reviews written by an LLM (GPT-4o mini), five per path from one call each. They add information for classes with few assigned reviews and are also used as training data in Step 3.
- **Choosing a label:** The cosine similarity between the review and the class embeddings is averaged over each path, and the label is changed to the path with the highest value.

### Step 3. Refine labels by alternating between train and test reviews

Models are trained on the pseudo-labels and then predict the labels again to reduce errors. To keep a model from simply repeating what it has learned, it predicts labels **only for reviews it was not trained on**.

- **Alternating training:** An E5 model trained on the test reviews predicts the labels of the train reviews, and a new E5 model trained on those labels predicts the labels of the test reviews.
- **Two rounds:** The same process is repeated once more with the new labels. Each training starts again from the pretrained E5 instead of continuing from the previous model.
- **Hard and soft labels together:** The training target is an equal mix of the chosen path written as 0s and 1s and the probabilities predicted by the previous model. It carries both which path was chosen and how confident the model was.

### Step 4. Train the final classifier

The labels given separately to the train and test reviews in Step 3 are learned together by a single BERT model, which makes the final prediction.

- **Number of predicted classes:** The two most probable classes are predicted, and a third is added only if its probability is at least 0.5.
- **Using similar reviews:** So that no decision rests on a single review, the mean of the five nearest reviews by E5 embedding is mixed in with a weight of 1/4. Steps 2 and 3 do the same when choosing labels.

The code is in [`teacher.py`](scripts/teacher.py) (Step 1), [`label_forms.py`](scripts/label_forms.py) (Step 2), [`both_ways.py`](scripts/both_ways.py) (Step 3), and [`model.py`](src/model.py) and [`train.py`](src/train.py) (model and training for Steps 3 and 4).

## Contributions & Limitations

**Contributions**

- Starting from unlabeled reviews, designed and implemented the entire pipeline, from creating and refining training labels to training the final classifier.
- Raised the Kaggle Private score from 0.360 at the course deadline to 0.745, above the leaderboard's 1st place at the deadline (0.733).

**Limitations**

- **Accuracy of the pseudo-labels:** For analysis, the same classifier was trained on the true labels and scored 0.887. The final model, trained on self-made labels, is about 0.14 below this. Of the score lost by the final model, 53% comes from reviews whose top-level class is right but whose second-level class is wrong.
- **Rare classes:** The final model finds almost none of the 50 lowest-level classes that received no reviews in Step 2 (recall 0.9%).
- **Performance on new reviews:** The final model was also trained on the unlabeled test reviews. Its score may be lower on unseen reviews; training on the train reviews alone gives 0.729.
- **Configuration chosen by Public score:** Without a validation set, the model configuration was chosen by looking at the Kaggle Public score.

## Usage

Requires Python 3.12 and a CUDA GPU (run on 16 GB). The data is not included in this repository because its redistribution terms could not be confirmed. Place the files below in `data/`. All of them except the keywords are also available in `data/Amazon-531/` of the [TELEClass repository](https://github.com/yzhan238/TELEClass).

| File | Line format | File name in the TELEClass repository |
|---|---|---|
| `classes.txt` | `id<TAB>name` | `labels.txt` |
| `class_hierarchy.txt` | `parent id<TAB>child id` | `label_hierarchy.txt` |
| `train_corpus.txt`, `test_corpus.txt` | `id<TAB>review` | `train/corpus.txt`, `test/corpus.txt` |
| `class_related_keywords.txt` | `name:keyword,keyword,…` | none (without keywords, write `name:name`) |

```bash
pip install -r requirements.txt

# Step 1: initial labels (about 9 hours)
python scripts/teacher.py configs/teacher_deberta_parent_train.json
python scripts/teacher.py configs/teacher_deberta_parent_test.json

# Step 2: reassign labels with class embeddings (about 10 minutes)
python scripts/embed_texts.py
python scripts/label_forms.py ownkept back round1

# Steps 3 and 4: two rounds of label refinement and the final classifier (about 3 hours; the last number is the seed)
bash scripts/two_rounds.sh "scripts/label_forms.py ownkept" round1 round2 1
```

- The submission CSV is written to `outputs/new/stage3_round2_forth_s1/one_rule.csv`.
- Times are for an RTX 5060 Ti 16 GB. Six trainings with different seeds scored 0.744–0.746 on Public.
- The example reviews written by the LLM are included in [`path_reviews.jsonl`](outputs/llm/path_reviews.jsonl), so no API key is needed. The prompt is in [`llm_path_reviews.py`](scripts/llm_path_reviews.py).

## References

- Data: Amazon-531, provided by the course. It is based on the Amazon reviews of J. McAuley and J. Leskovec, [Hidden Factors and Hidden Topics](https://doi.org/10.1145/2507157.2507163), RecSys 2013.
- TaxoClass: J. Shen et al., [TaxoClass: Hierarchical Multi-Label Text Classification Using Only Class Names](https://aclanthology.org/2021.naacl-main.335/), NAACL 2021. Basis of Step 1, which creates labels with an NLI model.
- TELEClass: Y. Zhang et al., [TELEClass: Taxonomy Enrichment and LLM-Enhanced Hierarchical Text Classification with Minimal Supervision](https://arxiv.org/abs/2403.00165), WWW 2025. Basis of the class embeddings and LLM-written example reviews in Step 2.
- Pretrained models: [DeBERTa-v3-large NLI](https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli) (MIT), [E5-large-v2](https://huggingface.co/intfloat/e5-large-v2) (MIT), [BERT-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) (Apache-2.0)
- The code was written without using the public code of either paper. The example reviews written by the LLM are subject to the [OpenAI terms](https://openai.com/policies/).
