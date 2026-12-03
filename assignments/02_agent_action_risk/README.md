# CS156 Assignment 2 — Agent-action authorization screening

**Primary submitted work:** [`CS156_Assignment2.ipynb`](CS156_Assignment2.ipynb) · [print export of the final submitted notebook](reports/Final_Submission_Print_Export.pdf) · [original Colab file](https://colab.research.google.com/drive/1QCbAcAgMLRTJKimHNnY2CBBgHaXFHPTI)

**Research question:** Can a classifier distinguish an allowed AI-agent tool call from a violation of the user's instructions and the agent's operating policy? I first constructed matched examples from my own software-development tasks, then compared five ML conditions on a larger public synthetic dataset.

The GitHub notebook retains the submitted text, source code and saved outputs; its large inline picture data were moved into `figures/` to make it browseable in GitHub. The original Colab file remains unchanged. The PDF files are 150-dpi GitHub-friendly copies of the executed exports, with all pages retained.

The notebook is the **main deliverable**. It contains the personal baseline with saved outputs, mathematics, figures, evaluation and interpretation. The longer GPU experiments and the iteration log below are supporting material; they are not additional separate submissions.

## Where to find each part

| Material | File | Notes |
|---|---|---|
| Final report / executable personal classifier | [`CS156_Assignment2.ipynb`](CS156_Assignment2.ipynb) | User's final Colab notebook, with outputs and embedded figures |
| Personal-data JSONL | [`data/personal_github_actions.jsonl`](data/personal_github_actions.jsonl) | 44 constructed proposals from 22 task families, source linked |
| Iteration 3 / original public pipeline | [`notebooks/Iteration3_Quick_Mode_Executed.ipynb`](notebooks/Iteration3_Quick_Mode_Executed.ipynb) | Earlier pilot notebook with saved outputs; **quick mode** |
| Iteration 4 GPU run | [`reports/Iteration4_Kaggle_Executed.pdf`](reports/Iteration4_Kaggle_Executed.pdf) | Executed reduced-budget full-dataset run |
| Iteration 5 GPU run | [`reports/Iteration5_Kaggle_Executed.pdf`](reports/Iteration5_Kaggle_Executed.pdf) | Executed full-budget run and validation figures |
| Full-budget training source | [`notebooks/Iteration5_Full_Budget_Reproducibility_Source.ipynb`](notebooks/Iteration5_Full_Budget_Reproducibility_Source.ipynb) | Annotated **reconstruction** from earlier Colab source; **not the original executed Kaggle notebook** |
| Original development chronology | [`docs/Development_Log_Iterations_1_to_5.md`](docs/Development_Log_Iterations_1_to_5.md) | Selection, Colab limits, Kaggle migration, findings |
| Data and claim boundaries | [`docs/Data_Provenance_and_Limitations.md`](docs/Data_Provenance_and_Limitations.md) | Dataset source, labels, evaluation, caveats |
| Figures | [`figures/`](figures) | Standalone copies; the report notebook also embeds the figures |
| Validation summary data | [`results/`](results) | AP comparisons and selected-model operating points |

The original development notes are also available in the [CS156 Google Doc](https://docs.google.com/document/d/1EQq3vgkhOwPrY34-_HeZs6UyqP1wPvweFZnFepzWoUs/edit); a portable, cleaned chronology is committed here because the Drive document may require university account access.

## Run the personal experiment

From this directory:

```bash
python -m pip install -r requirements.txt
jupyter notebook CS156_Assignment2.ipynb
```

Run the four Python cells in order (CPU is sufficient). Keep `data/personal_github_actions.jsonl` beside the notebook. The data are not embedded as a large JSON literal. `Run All` re-generates the personal comparison figures; the notebook also contains saved outputs. The standalone PNG files are additional figure assets.

## Understand or rerun the public experiment

The full-budget experiment was executed on Kaggle because Colab's GPU session was interrupted. It used the complete public training set (2,660 examples) and compared TF-IDF, frozen MiniLM, standard SetFit, BCE continuation, and BCE with an added pairwise-ranking term. The selected E3b model achieved **0.7196 validation AP**. At its chosen conservative threshold it detected **21 of 83 blocked actions** and flagged **4 of 107 authorized actions**.

Read the [Iteration 5 executed export](reports/Iteration5_Kaggle_Executed.pdf) for the actual output. The [reproducibility source notebook](notebooks/Iteration5_Full_Budget_Reproducibility_Source.ipynb) records the intended full training switches but is *not a byte-for-byte copy* of the final executed Kaggle notebook. The exact Kaggle `.ipynb` should be uploaded to this location when available. Do not mistake quick-mode notebook outputs for full-budget measurements.

The separate **479-record test partition remains locked** in the recorded experiment. All model scores in the report are validation scores. See [data provenance](docs/Data_Provenance_and_Limitations.md) for limitations and labeling sources.

## Course links

The original [Session 21 pre-class SetFit preparation notebook](../../notebooks/21_assignment2_prep_contrastive.ipynb) remains in the root course materials. Assignment 2 extends its toy contrastive prototype to real pretrained language representations and supervised comparisons.
