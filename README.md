# Hierarchical Multi-Label Text Classification

[![English](https://img.shields.io/badge/Language-English-blue)](README.en.md)
[![Korean](https://img.shields.io/badge/Language-Korean-red)](README.md)

정답 라벨 없이, 주어진 class 이름 · 계층 · keyword만으로 Amazon 상품 리뷰를 531개 class로 분류한 프로젝트입니다.
고려대학교 DATA304 빅데이터분석 수업의 파이널 프로젝트로 시작했고, 제출한 뒤에 처음부터 다시 만들며 개선했습니다.

## 결과

<img src="assets/results.png" width="820" alt="단계별 Samples F1">

| Samples F1 | Kaggle Public | Kaggle Private | test 전체 |
|---|:---:|:---:|:---:|
| 수업 제출본 (2025-12) | 0.366 | 0.360 | 0.363 |
| **최종 모델** | **0.745** | **0.745** | **0.745** |

- **Samples F1:** 리뷰마다 예측한 class와 정답 class의 F1을 구해 평균한 값
- test 전체 점수는 모델을 고정한 뒤 [공개된 정답 파일](https://github.com/yzhan238/TELEClass)로 계산했습니다. 정답은 분석에만 썼고, 그림의 마지막 막대도 분석용입니다.

최종 모델의 예측 예시입니다. 설명을 위해 고른 리뷰이며, 정답 여부는 표시하지 않았습니다.

| 리뷰의 앞부분 | 예측 |
|---|---|
| conair cs15tcs professional straight styles straightening iron … | beauty > hair care > styling tools |
| pet goods lion 's head double diner elevated pet feeder … | pet supplies > dogs > feeding watering supplies |
| harry potter uno special edition game … | toys games > games |

<details>
<summary><b>논문과의 비교</b></summary>
<br>

같은 dataset(Amazon-531)의 test 전체 점수입니다. 논문의 값은 TELEClass 논문의 표에서 옮겼습니다.

| 방법 | 학습에 쓴 리뷰 (모두 라벨 없음) | Samples F1 |
|---|---|:---:|
| TaxoClass (NAACL 2021) | train | 0.593 |
| TELEClass (WWW 2025) | train | 0.648 |
| 이 프로젝트, train 리뷰만 사용 (한 바퀴, seed 하나) | train | 0.729 |
| 이 프로젝트, 최종 모델 | train + test | 0.745 |

정답을 만드는 데 쓴 모델의 크기와 주어진 정보가 서로 달라서, 방법의 우열을 가리는 표는 아닙니다. 논문의 방법을 같은 조건에서 다시 돌려 보지는 않았습니다.

</details>

<details>
<summary><b>구성 요소를 바꿔 본 실험</b></summary>
<br>

| 바꾼 것 | test 전체 점수의 변화 |
|---|:---:|
| 가상 리뷰를 쓰지 않음 | −0.021 |
| 정답을 확률만으로 가르침 | −0.016 |
| test 리뷰를 학습에 쓰지 않음 | −0.010 |
| 정답을 다른 쪽이 아니라 배운 모델이 스스로 다시 붙임 | −0.008 |
| 정답을 고른 경로만으로 가르침 | −0.004 |
| 서로 정답 붙이기를 한 바퀴만 함 | −0.004 |
| 마지막 분류기 없이 ③의 모델이 바로 답함 | −0.002 |
| 답할 때 이웃 규칙을 쓰지 않음 | −0.001 |

마지막 분류기 줄만 최종 구성에서 쟀습니다. 나머지는 ②의 세부 규칙이 조금 다른 이전 구성에서 쟀고, 위 다섯 줄은 한 바퀴 · seed 하나의 값입니다.

</details>

## 핵심 Challenge

- **정답 라벨이 없음:** train 리뷰에도 정답이 없어서, 지도 학습을 바로 할 수 없음
- **이름만으로는 class의 내용을 알기 어려움:** 매니큐어 리뷰의 정답은 `makeup > nails`이지만, 이름만 보면 `tools accessories > nail tools`가 더 그럴듯함
- **틀린 정답이 굳어짐:** 스스로 만든 정답에는 틀린 것이 섞여 있는데, 모델은 배운 리뷰에 다시 정답을 붙이게 해도 배운 정답을 95% 그대로 되풀이함

## 핵심 설계

```mermaid
flowchart LR
    A["class 이름, 계층"] --> B["① 첫 배정"] --> C["② class 벡터로<br>다시 배정"] --> D["③ 서로 정답 붙이기<br>(두 바퀴)"] --> E["④ 마지막 분류기"] --> F["답안"]
```

과제의 정답은 리뷰마다 class 2 ~ 3개입니다. 이것을 대분류 → 중분류 → 소분류로 이어지는 **한 경로**로 보고, 단계마다 리뷰 하나에 경로 하나를 고릅니다.

### ① 첫 배정

- **NLI (Natural Language Inference, 한 문장이 다른 문장을 뜻하는지 판단하는 과제) 모델 사용:** 리뷰가 "this product is about {부모 class}, specifically {class}."를 뜻할 확률을 계산
- 끝까지 가는 경로 511개 가운데 확률의 곱이 가장 큰 경로를 고름. 학습은 하지 않음

### ② class 벡터로 다시 배정

- **class 벡터:** class 글(이름 + keyword)과 ①에서 배정된 리뷰의 평균에, 가상 리뷰의 평균을 더함
- **가상 리뷰:** LLM (Large Language Model, GPT-4o-mini)이 경로마다 5편씩 쓴 글. 배정된 리뷰가 적은 class를 보충함
- 리뷰와 경로 위 class 벡터의 cosine 평균이 가장 큰 경로를 첫 정답으로 함. 글은 문장 embedding 모델 E5로 벡터로 바꿈

### ③ 서로 정답 붙이기

- test 리뷰의 첫 정답을 배운 E5가 train 리뷰에 정답을 붙이고, 그 정답을 배운 새 E5가 test 리뷰에 정답을 다시 붙임
- 배운 정답을 되풀이하지 않도록, 언제나 모델이 **배우지 않은 쪽**의 리뷰에 정답을 붙임
- 두 바퀴 반복(학습 네 번). 매번 공개된 E5에서 새로 시작하고, 가상 리뷰도 함께 배움

### ④ 마지막 분류기

- BERT가 train과 test 리뷰에 붙은 정답을 함께 배움. 답을 낼 때는 이 모델 하나만 사용
- **답안 규칙:** 확률이 높은 class 둘을 내고, 셋째는 0.5 이상일 때만 냄

### 학습 식 (③, ④ 공통)

```math
L = \frac{1}{N}\sum_{d}\sum_{c} \mathrm{BCE}\big(y_{dc},\ \sigma(h_d^{\top} B\, e_c)\big), \qquad y_{dc} = 0.5\,\mathbb{1}[c \in \mathrm{path}_d] + 0.5\,p_{dc}
```

<br>

| 항 | 뜻 | 역할 |
|---|---|---|
| $`h_d`$ | 리뷰 $`d`$를 읽은 E5(③) 또는 BERT(④)의 첫 토큰 벡터 | 리뷰를 나타냄 |
| $`e_c`$ | class $`c`$의 벡터. class 이름의 단어 embedding 평균에서 시작해 함께 학습 | class를 나타냄 |
| $`B`$ | 두 벡터를 잇는 행렬 | 리뷰와 class의 점수를 계산 |
| $`\mathbb{1}[c \in \mathrm{path}_d]`$ | 앞 단계가 고른 경로에 class $`c`$가 있으면 1 | 고른 정답을 또렷하게 유지 |
| $`p_{dc}`$ | 앞 단계가 계산한 class $`c`$의 확률 | 얼마나 확실한지를 전달 |

- BCE (Binary Cross-Entropy): class마다 맞다 / 아니다를 따로 배우는 loss. $`N`$은 리뷰 수, $`\sigma`$는 sigmoid
- 가상 리뷰는 확률 없이 자기 경로만 정답으로 배움
- $`p_{dc}`$는 첫 정답(②)에서는 경로 점수의 softmax로, 그 뒤에는 앞 단계 모델의 출력으로 계산
- **이웃 규칙:** ②의 리뷰 벡터, ③에서 정답을 붙일 때의 확률, ④에서 답을 낼 때의 확률에는 E5 벡터가 가장 가까운 리뷰 다섯의 평균을 1/4 섞음

자세한 구현은 [`simple_pipeline.py`](scripts/simple_pipeline.py)와 [`label_forms.py`](scripts/label_forms.py)(②, 이웃 규칙), [`both_ways.py`](scripts/both_ways.py)(③), [`model.py`](src/model.py)와 [`train.py`](src/train.py)(분류기)를 참고해 주세요.

## Contribution & Limitations

**Contribution**

- 과제에서 데이터와 제출 형식 예시만 제공받아, 정답을 만드는 단계부터 분류기까지 전체 파이프라인을 설계하고 구현했습니다.
- test 전체의 Samples F1을 수업 제출본의 0.363에서 0.745로 올렸습니다.
- 구성 요소마다 더 간단한 방법과 점수를 비교했고, 오답을 분석해 점수를 가장 많이 잃는 곳이 중분류임을 확인했습니다.

**Limitations**

- **중분류:** 잃은 점수의 53%가 대분류는 맞고 중분류부터 틀린 리뷰에서 나옵니다. 같은 분류기를 정답으로 학습하면 0.887이므로, 정답을 스스로 만들면서 잃는 몫이 큽니다.
- **드문 class:** 첫 정답에 한 번도 나오지 않은 소분류 50개는 마지막 모델도 거의 찾지 못합니다(recall 0.9%).
- **test 리뷰 사용:** 과제가 허용한 대로 라벨 없는 test 리뷰를 학습에 씁니다. train 리뷰만 쓴 구성의 점수는 0.729입니다.
- **작은 차이:** 구성은 Kaggle Public 점수를 보며 골랐습니다. 0.003보다 작은 차이는 Private에서 뒤집히기도 했습니다.
- **LLM 호출:** 최종 파이프라인은 511번을 쓰지만, 제출 뒤 개발 과정 전체에서는 2,336번을 썼습니다(과제의 한도는 1,000번).

## 실행법

Python 3.12와 CUDA GPU(16GB에서 실행)가 필요합니다. 데이터는 재배포 조건을 확인하지 못해 넣지 않았으므로, 아래 파일을 `data/`에 두어야 합니다.

| 파일 | 한 줄의 형식 | [TELEClass 저장소](https://github.com/yzhan238/TELEClass)의 `data/Amazon-531/`에서 같은 파일 |
|---|---|---|
| `classes.txt` | `번호<TAB>이름` | `labels.txt` |
| `class_hierarchy.txt` | `부모 번호<TAB>자식 번호` | `label_hierarchy.txt` |
| `train_corpus.txt`, `test_corpus.txt` | `번호<TAB>리뷰` | `train/corpus.txt`, `test/corpus.txt` |
| `class_related_keywords.txt` | `이름:keyword,keyword,…` | 없음 (수업 제공) |

keyword 파일이 없으면 줄마다 `이름:이름`으로 채워 class 이름만 쓸 수 있습니다.

```bash
pip install -r requirements.txt

# ① 첫 배정 (약 9시간)
python scripts/teacher.py configs/teacher_deberta_parent_train.json
python scripts/teacher.py configs/teacher_deberta_parent_test.json

# ② E5 벡터와 첫 정답 (약 10분)
python scripts/embed_texts.py
python scripts/label_forms.py ownkept back round1

# ③ 서로 정답 붙이기 두 바퀴, ④ 마지막 분류기 (약 3시간, 마지막 숫자는 seed)
bash scripts/two_rounds.sh "scripts/label_forms.py ownkept" round1 round2 1

# 답안: outputs/new/stage3_round2_forth_s1/one_rule.csv
```

- 시간은 RTX 5060 Ti 16GB 기준입니다. 같은 구성을 여섯 번 학습한 Public 점수는 0.7443 ~ 0.7458이었습니다.
- LLM이 쓴 가상 리뷰는 [`outputs/llm/path_reviews.jsonl`](outputs/llm/path_reviews.jsonl)에 들어 있어 API key가 필요 없습니다. 만들 때 쓴 prompt는 [`llm_path_reviews.py`](scripts/llm_path_reviews.py)에 있습니다.

## 참고자료

| 항목 | 출처 | 라이선스 / 사용 |
|---|---|---|
| 데이터 | 과제 제공 Amazon-531 (McAuley and Leskovec, RecSys 2013의 Amazon 리뷰) | 재배포 조건을 확인하지 못해 포함하지 않음 |
| 기본 코드 | 없음 (과제는 제출 형식 예시 notebook만 제공) | – |
| TaxoClass | [Shen et al., NAACL 2021](https://aclanthology.org/2021.naacl-main.335/) | ①의 출발점. 논문을 보고 구현 |
| TELEClass | [Zhang et al., WWW 2025](https://arxiv.org/abs/2403.00165) | ②의 class 벡터와 가상 리뷰의 출발점. 저장소의 코드는 쓰지 않음 |
| NLI 모델 | [DeBERTa-v3-large-mnli-fever-anli-ling-wanli](https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli) | MIT |
| E5 | [e5-large-v2](https://huggingface.co/intfloat/e5-large-v2) | MIT |
| BERT | [bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) | Apache-2.0 |
| 가상 리뷰 | GPT-4o-mini로 생성 | [OpenAI 이용 약관](https://openai.com/policies/) 적용 |
