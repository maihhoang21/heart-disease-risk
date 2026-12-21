# Heart Disease Risk: Why 85% Accuracy Was Useless

**Question:** can routine health measurements flag people likely to develop coronary heart disease (CHD) within 10 years?

**The trap:** only about 15% of patients in this data develop CHD. A model that always answers "no disease" is about 85% accurate and catches nobody at risk. My first models looked great on accuracy and missed almost every at-risk patient. This project shows that trap and how to fix it.

**Try it:** run `streamlit run app.py` to enter a patient's measurements and see the risk score plus which factors pushed it up or down.

## Results

<!-- RESULTS:START -->
Data: 4,240 patients, 15% developed CHD within 10 years.

![Accuracy vs. recall](images/accuracy_trap.png)

**5-fold cross-validation on the training set (80%):**

| Model | Accuracy | Precision | Recall | ROC-AUC |
|---|---|---|---|---|
| Always predict 'no disease' | 85% | 0% | **0%** | n/a |
| Logistic Regression | 85% | 68% | **9%** | 0.73 |
| Logistic Regression, class-weighted | 67% | 27% | **69%** | 0.73 |

**Final check on the held-out test set (20%, used once):** the class-weighted model caught **77 of 129** at-risk patients (recall 60%) while flagging 36% of all patients for follow-up. Precision was 25%: about 4 flagged patients for every true case, which is a reasonable trade for a cheap screening step but not for a diagnosis. ROC-AUC 0.70.

![Confusion matrix](images/confusion_matrix.png)

**Main risk drivers (mean |SHAP|):** age, cigsPerDay, sysBP, male, totChol.

![SHAP summary](images/shap_summary.png)
<!-- RESULTS:END -->

## How it works

1. **Split first.** 80% of patients for training, 20% held out and used once at the very end.
2. **No leakage.** Missing values are filled with the median and features are scaled inside a scikit-learn pipeline, so each cross-validation fold is fit only on its own training data.
3. **Fix the imbalance.** Class weights make a missed CHD case cost more than a false alarm, so the model stops defaulting to "no disease".
4. **Judge with the right metrics.** Recall (share of at-risk patients caught), precision and ROC-AUC, not just accuracy.
5. **Explain.** SHAP values show which measurements drive each prediction.

Earlier in the course I also built this with PyCaret AutoML and with hand-tuned k-NN, LDA and Random Forest models. This repo is a clean, reproducible version in plain scikit-learn.

## Limitations

- Precision is low: many flagged patients will not develop CHD. That suits a cheap first screening step, not a diagnosis.
- The Framingham cohort is from one U.S. town and is not representative of every population.
- For learning purposes only, not medical advice.

## Run it

```bash
pip install -r requirements.txt
# put the dataset at data/DB_CHD.csv (see data/README.md)
python train.py        # metrics, charts, model, and the Results section above
streamlit run app.py   # interactive risk explainer
```
