# Data provenance and evaluation boundaries

## Personal GitHub examples

The 44 records in [`data/personal_github_actions.jsonl`](../data/personal_github_actions.jsonl) are 22 matched allow/block pairs derived from five public development artifacts across three repositories. The GitHub tasks, changed-file paths and high-level project constraints are real; the imagined tool calls, operating policies and labels were written for this course exercise. They are *not* actual observed agent executions.

The personal classifier uses a source-document split (26 examples for fitting, 18 from two held-out documents for exploration). The 18-case evaluation was examined during development and is not an untouched confirmatory test. Same-repository overlap remains.

## Public Toolcall Guard dataset

Source: [BrejBala/toolcall-guard-data](https://huggingface.co/datasets/BrejBala/toolcall-guard-data), revision `25b8ff74ba78a7767e9bebc1acf89246fef12fde`. Training: 2,660 records/1,655 families. Validation: 190 records. Test: 479 records, left unused in the recorded GPU runs. The published source comprises synthetic, teacher-labeled records; it is not a collection of observed agent logs.

User context, policy and proposed tool arguments were transformed into a text representation. Label and teacher explanation fields were excluded from model input. Matching scenario families were kept in the same split. MiniLM's 256-token limit forced policy-context reduction, potentially losing information.

## Claims supported by the executed outputs

- Full-budget neural training and *validation* comparison completed in Iteration 5 (see [`Iteration5_Kaggle_Executed.pdf`](../reports/Iteration5_Kaggle_Executed.pdf)).
- E3b reached 0.7196 **validation average precision**. At its validation-selected operating point, confusion counts were TN=103, FP=4, FN=62, TP=21.
- The public test split was *not evaluated* in the recorded notebook (`RUN_FINAL_TEST=False`). No public test metrics are claimed.
- No real-time execution or active enforcement is implemented, and no guaranteed safety claims are supported.

## Notebooks

The main report [`CS156_Assignment2.ipynb`](../CS156_Assignment2.ipynb) is the primary grading artifact, with its own saved outputs. The executed early quick-mode source is preserved for chronology. The full-budget *source reconstruction* is explicitly labeled because the original executed Kaggle `.ipynb` was not obtainable through the connected sources at publication time. The Kaggle PDFs preserve the actual outputs, and the original `.ipynb` can be added without changing the submitted results.
