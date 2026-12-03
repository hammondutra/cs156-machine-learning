Iteration 1: PCW for Session 21 (~4 hours total)
For my CS156 Session 21 Pre-Class Work, I developed an initial machine learning prototype focused on detecting potentially unsafe behavior by AI agents.
I selected SetFit (Sentence Transformer Fine-Tuning), which combines transfer learning and contrastive learning to adapt pretrained language models using relatively few labeled examples.
In the Jupyter notebook, I implemented a simplified version of its contrastive-learning approach using Python and NumPy:
Created 16 synthetic examples of authorized and unsafe AI-agent actions, including accessing files, deploying software, and modifying permissions.
Converted these examples into numerical vectors using bag-of-words encoding.
Generated 120 training pairs and trained a 12-dimensional representation using cosine similarity and gradient descent.
Evaluated whether the model learned to bring similar examples closer together while separating examples from different classes.
Results: Training loss decreased from 0.326 to approximately 0.000, while average same-class similarity increased from 0.569 to 0.978. Different-class similarity decreased from 0.616 to approximately −0.005.
These results demonstrate successful learning on the training examples, but not yet generalization to unseen security threats.
Iteration 2: Real Data Integration and Initial Contrastive Learning (~2 hours)
Expanded the initial prototype from Session 21 by replacing the manually created examples with real dataset records of AI-agent behavior.
For that, I used the publicly available Toolcall Guard dataset from Hugging Face, containing 3,329 labeled AI-agent actions classified as “allow” or “block.”
In the updated Google Colab notebook, I implemented the following:
Downloaded and loaded the dataset using the Hugging Face API, containing 2,660 training, 190 validation, and 479 testing records.
Inspected the label distributions and available fields, including agent policies, conversation histories, proposed tool calls, and authorization labels.
Developed a preprocessing function that converts structured agent-action records into textual representations suitable for machine learning.
Randomly selected 16 real training examples (8 authorized and 8 blocked actions) to test the existing contrastive-learning implementation.
Converted these examples into 1,655-dimensional bag-of-words vectors and generated 120 labeled training pairs.
Trained a 12-dimensional projection using cosine similarity, an analytical gradient, and gradient descent.
Results: Training loss decreased from 0.422 to approximately 0.000, while average same-class similarity increased from 0.162 to 0.983. Different-class similarity decreased from 0.198 to approximately 0.000.
These results demonstrate that our simplified model can learn to separate labeled examples from the actual dataset rather than relying on manually constructed examples. However, the experiment still evaluates only training pairs and does not establish generalization to unseen agent behavior.
Next step: Analyze the full dataset's structure, quality, and potential biases before selecting models and evaluation metrics. We can then experiment with pretrained Sentence Transformers, SetFit fine-tuning, and alternative anomaly-detection methods, using the existing validation and testing splits to measure performance.
The long-term objective is to integrate the resulting model into a cybersecurity system capable of evaluating potentially unsafe AI-agent actions before they are executed.

Iteration 3: Policy-Aware Learning and Validation of Multiple Models (~6.5 hours)
For the third iteration of my CS156 machine learning pipeline, I expanded the project beyond the simplified NumPy implementation by training and comparing multiple machine learning models on labeled AI-agent actions.
The central research question was whether a policy-aware pairwise ranking objective could improve the model's ability to distinguish authorized from unauthorized actions occurring in similar contexts.
In the updated Google Colab notebook, I implemented the following:
Developed a preprocessing pipeline incorporating user requests, proposed tool calls, relevant authorization policies, trusted session context, and recent tool-call history. Used token-budget-aware preprocessing to fit the inputs within MiniLM's 256-token limit.
Created family-disjoint training, validation, and testing sets to prevent related scenarios from appearing across splits. For the initial experiment, QUICK_MODE=True selected 300 training records across 180 families, while retaining all 190 validation records and keeping the 479 test records locked.
Compared five models: E1: TF-IDF + Logistic Regression; E2: frozen MiniLM embeddings + Logistic Regression; E3: standard SetFit; E3b: SetFit-initialized training with binary cross-entropy; and E4: the same training procedure with an additional pairwise ranking loss.
Generated 120 matched training pairs containing authorized and blocked actions from related scenarios, allowing the model to learn distinctions that depend on task context rather than simply identifying dangerous-looking commands.
Evaluated performance using average precision (AP), ROC-AUC, precision, recall, F1-score, false-positive rate, and within-family ranking accuracy. E3b and E4 shared the same initialization and additional training budget to isolate the effect of the custom ranking objective.
Results: The BCE-only continuation (E3b) achieved the highest validation average precision (0.5145), narrowly outperforming E4 (0.5131) and TF-IDF (0.5122). Standard SetFit achieved the highest within-family ranking accuracy (0.6667).

The custom pairwise ranking objective did not improve average precision over the BCE-only control in this initial experiment. E4's average precision was 0.0014 lower, while both achieved the same family-ranking accuracy (0.5867).
At the selected validation threshold, E3b detected 10 of 83 blocked actions, while incorrectly flagging 5 of 107 authorized actions, corresponding to 12.0% recall and a 4.7% false-positive rate.

These results demonstrate that the pipeline can train and evaluate several approaches on held-out scenario families. However, the discrimination performance remains limited, and the custom objective has not yet demonstrated an improvement.
The experiment also highlights important limitations: the dataset consists of synthetically generated, teacher-labeled examples, authorization context must be compressed to fit the encoder, and the models were trained using only a subset of the available data.
Next step: Run the full training experiment with QUICK_MODE=False while keeping the test set locked. Compare whether larger training samples and additional optimization improve generalization, and investigate why the pairwise ranking objective has not yet outperformed standard binary classification.
Iteration 4: Migrating to Kaggle and Running Full-Dataset Training with Reduced Compute
I attempted to expand the previous experiment from a 300-record pilot to the complete dataset of 2,660 training records. However, the increased computational requirements introduced another challenge.
Initially, I attempted to run the full experiment on Google Colab, with two SetFit encoder-training epochs and five contrastive-pair iterations. This configuration generated 26,600 training pairs and required 3,326 optimization steps. However, the Colab runtime was interrupted after completing approximately 1,766 steps (53%), apparently because of GPU usage limitations. Since the training had not finished, the remaining cells could not execute and the experiment did not produce complete results.
To overcome this limitation, I migrated the notebook to Kaggle Notebooks. I also introduced a more computationally efficient training configuration to verify that the full-data pipeline could execute successfully before attempting the original training budget again.
In the migrated notebook, I implemented the following:
Preserved the complete Toolcall Guard dataset, with 2,660 training records across 1,655 scenario families, 190 validation records, and 479 test records.
Configured a Kaggle Tesla T4 GPU environment and updated the notebook's artifact directory to save outputs under /kaggle/working.
Kept QUICK_MODE=False to use all training examples, but reduced SetFit training to one encoder epoch and one pair-generation iteration, producing 5,320 contrastive pairs instead of 26,600.
Reduced the additional pairwise training stage to two epochs, using 1,005 matched authorized/blocked training pairs.
Enabled periodic model checkpointing and successfully executed all five experimental conditions: TF-IDF, frozen MiniLM, standard SetFit, BCE-only continuation, and the custom policy-aware ranking model.
Repeated validation-only evaluation using average precision, ROC-AUC, within-family ranking accuracy, and a decision threshold targeting a maximum 5% false-positive rate. The final test set remained locked.
Results: The BCE-only continuation (E3b) achieved the highest validation average precision (0.6996), followed very closely by TF-IDF (0.6986) and the policy-aware ranking model (0.6896). Standard SetFit achieved 0.5801, while frozen MiniLM achieved 0.5649.

Although the custom ranking objective improved substantially compared with the earlier small-data pilot, it still did not outperform its BCE-only control. E4's average precision was approximately 0.0101 lower, and its within-family ranking accuracy was 0.0533 lower than E3b.
The selected E3b model correctly identified 27 of 83 blocked actions on validation, compared with 10 of 83 in Iteration 3. It incorrectly flagged 5 of 107 authorized actions, giving a recall of 32.5% and a false-positive rate of 4.7% at the selected threshold.

These results suggest that increasing the amount of training data and adjusting optimization can improve performance substantially, although the changes in dataset size and training budget prevent attributing the improvement to a single factor.
This iteration also revealed that a relatively simple TF-IDF classifier remained highly competitive with the deep learning approaches. The improvement provided by more complex representation learning was therefore not automatic, reinforcing the importance of meaningful baselines and controlled comparisons.
Overall, this iteration successfully established a reproducible, full-dataset training pipeline. Nevertheless, it remains an intermediate experiment because the neural models were trained with a reduced optimization budget, and their performance is still insufficient for reliable real-world authorization enforcement.
Next step — Iteration 5: Return to the originally planned full training configuration, increasing SetFit to two encoder epochs and five contrastive-pair iterations, and extending the matched-pair training to three epochs. Compare the resulting models against Iteration 4 to determine whether additional optimization improves generalization, particularly for the custom ranking objective. After selecting the final model using validation data, conduct a single evaluation on the untouched test set.

---

## Iteration 5: Full-Budget SetFit Training and Evaluation of Contextual Authorization Models

Building on Iteration 4's successful full-dataset, reduced-compute Kaggle experiment, I returned to the originally planned neural training budget to investigate whether additional contrastive fine-tuning and matched-pair optimization would improve the classification of proposed AI-agent actions. The main hypothesis was that extra training might strengthen the policy-sensitive representation learned by SetFit, and especially benefit the custom pairwise-ranking extension.

I preserved the **same Hugging Face Toolcall Guard dataset revision** (`25b8ff74ba78a7767e9bebc1acf89246fef12fde`), preprocessing, train/validation/test partitions, seed (`7`), and five experimental conditions as Iteration 4. The training set still contained **2,660 examples from 1,655 scenario families**; model selection used the same **190 validation examples (83 block, 107 allow)**. The **479 test records remained locked** (`RUN_FINAL_TEST=False`). This allowed me to study the consequences of a larger training budget without deliberately changing the feature representation or evaluation procedure.

For the full-budget run on Kaggle's GPU environment, I made the following changes:

- Set `QUICK_MODE=False`, ensuring all 2,660 training records remained in use.
- Increased SetFit encoder training from **1 to 2 epochs** and contrastive pair-generation iterations from **1 to 5**, expanding the generated SetFit pairs from **5,320 to 26,600**.
- Increased E3b/E4 matched-family continuation from **2 to 3 epochs**, retaining **1,005 authorized/blocked training pairs**, the same training order and initialization within the E3b-versus-E4 ablation, and `LAMBDA_PAIR=0.8` for E4.
- Saved artifacts in a distinct `iteration5_full_budget` directory, preserving Iteration 4's reduced-budget results and avoiding their replacement.
- Recomputed validation AP, ROC-AUC, precision, recall, F1, false-positive rate (FPR), and family-weighted within-family ranking. As previously, model selection used **average precision**, while each model's decision threshold was separately selected to target **no more than 5% FPR on validation**.

**Results:** All three trainable-transformer approaches improved in validation average precision. Standard SetFit (E3) rose from **0.5801 to 0.6201** (+0.0400); BCE-only continuation (E3b) from **0.6996 to 0.7196** (+0.0199); and the custom policy-aware ranking model (E4) from **0.6896 to 0.7157** (+0.0262). The TF-IDF (E1, 0.6986) and frozen-embedding (E2, 0.5649) baselines were unchanged, consistent with their fixed training procedures.

**[INSERT TABLE 1 HERE — Validation comparison of E1, E2, E3, E3b, and E4 in Iterations 4 and 5. Show both AP values and their differences; optionally include ROC-AUC. Use `Iteration4_vs_Iteration5_Metrics.csv`.]**

**[INSERT FIGURE 1 HERE — `figures/Figure_1_Iteration4_vs_Iteration5_AP.png`. Caption: *Validation average precision for five agent-action classifiers before and after increasing the neural training budget. Dashed line indicates the blocked-class prevalence of 83/190 (43.7%). All figures are validation results; no test scores are shown.*]**

E3b **remained the strongest model by overall AP (0.7196)**. E4 nearly matched it (0.7157), but remained **0.0038 AP points lower**. Crucially, the custom ranking objective now achieved **0.0133 higher within-family ranking accuracy** than the BCE-only control; in Iteration 4 it had been **0.0533 lower**. This sign reversal is consistent with the added ranking objective becoming more effective at its targeted task after additional optimization. However, it is only a small difference on one validation split. It does not demonstrate statistically reliable superiority, nor does better pairwise ranking automatically imply better authorization decisions at a fixed threshold.

**[INSERT A SHORT ABLATION CALLOUT OR TABLE 2 HERE — E4 minus E3b: Iteration 4 AP −0.0101 and family ranking −0.0533; Iteration 5 AP −0.0038 and family ranking +0.0133. Note that SetFit pretraining *and* continuation epochs increased together, so the change cannot be attributed to one training change in isolation.]**

The operational performance revealed an important trade-off. Although E3b's overall AP increased, its **validation-selected 5%-FPR operating point became more conservative**. In Iteration 4, E3b detected **27 of 83 blocked actions** (32.5% recall), with **5 of 107 authorized actions incorrectly flagged** (4.7% FPR). In Iteration 5, it detected only **21 of 83 blocked actions** (25.3% recall), while flagging **4 of 107 authorized actions** (3.7% FPR). Its confusion matrix was therefore **TP=21, FN=62, FP=4, TN=103**, at a validation threshold of approximately **0.6716**. This does not contradict the AP improvement: AP evaluates ranking quality over many decision thresholds, while operational recall depends on one chosen threshold.

**[INSERT FIGURE 2 HERE — `figures/Figure_2_E3b_Operating_Point.png`. Caption: *E3b unsafe-action recall and false-positive rate at separately validation-selected thresholds in the two runs. A higher AP does not guarantee higher recall at the selected low-FPR operating point.*]**

**[INSERT FIGURE 3 HERE — `figures/Figure_3_Original_Iteration5_PR_Curves_and_Confusion.png`, extracted from the saved Iteration 5 notebook output (PDF page 21). Caption: *Iteration 5 precision–recall curves for all five models and confusion matrix for the AP-selected E3b model on held-out validation families (TN=103, FP=4, FN=62, TP=21).*]**

There is another important practical finding: the simple **TF-IDF + Logistic Regression baseline achieved 0.6986 AP** and, at its own validation-selected low-FPR threshold, caught **28 of 83 blocked actions (33.7% recall)**, compared with E3b's 21. The more complex model therefore improved the *overall ranking* but did not decisively improve this operational objective. This suggests that the synthetic dataset includes predictive lexical patterns, and that pretrained semantic representations plus contrastive learning do not automatically outperform well-tuned classical features.

**Interpretation and limitations:** Iteration 5 confirms that additional optimization can improve the held-out validation rankings of transformer-based models. It also supplies an informative negative/qualified result: the novel pairwise loss gives a small within-family ranking advantage, but E3b remains better on AP and the chosen low-FPR trade-off is still weak. These conclusions are limited by the **synthetic, teacher-labeled dataset**, the **256-token representation with potentially omitted authorization details** (50 of 8,110 proposed-call argument keys were missing in the preprocessing audit), a **single training seed**, and **repeated comparison on a 190-record validation set**. Threshold estimates are especially unstable at this size: one extra false positive changes FPR by approximately 0.93 percentage points. Furthermore, the experiment does not test live AI agents or provide evidence that a probabilistic classifier can safely enforce permissions on its own.

**Conclusion:** The pipeline is a complete, reproducible research demonstration with meaningful baselines, family-disjoint evaluation, and a controlled ranking-loss ablation. It is **not a production-ready autonomous authorization system**. E3b is the provisional AP-selected model, and deterministic permission checks would still need to enforce hard security boundaries. The next stage is to freeze the selected model and validation threshold, perform **one final held-out test evaluation**, and document whether the apparent validation gains carry over to unseen test families. Subsequent research can examine multiple seeds, uncertainty estimates, richer contextual retrieval, and performance on real or sandbox-generated agent traces.
