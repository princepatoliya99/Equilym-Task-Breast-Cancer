# Set A implementation plan

Build a CPU-only educational classifier for the 30 ordered Wisconsin breast tissue measurements. The candidate trains and explains it. The evaluator can reproduce it, inspect a missed malignant case and submit an example using one command.

| Minutes | Work | Completion check |
| --- | --- | --- |
| 0–30 | Inspect the bundled dataset. Print the first ten rows, dimensions, descriptive statistics, class labels, missing counts and duplicates. Create both EDA figures. | Record five informative features and two numerical observations. Keep modelling decisions independent of the holdout. |
| 30–50 | Remove exact duplicate records, document the count, then stratify 80/20 with seed 42. Put standardization inside the logistic regression pipeline. | Verify 455 training rows and 114 reserved rows in the bundled data. |
| 50–90 | Compare a stratified dummy baseline, logistic regression and a 200-tree random forest. Use the same five shuffled stratified training folds. | Record mean and standard deviation of accuracy and macro F1, plus malignant recall, misses and benign false alarms. |
| 90–120 | Fix the model and threshold. Refit on the complete training split, then evaluate once on the test split. | Report both classes, macro averages and a labelled confusion matrix. Investigate one error. |
| 120–150 | Save the whole fitted pipeline. Build the JSON-file CLI and valid example. | Return both probabilities for valid input and an actionable error for invalid input. |
| 150–170 | Run the frozen training procedure twice. Exercise the CLI in a fresh process, check the saved metrics and finish the README. | Compare run outputs and reproduce the documented example. |
| 170–180 | Package and check the project. Implement and test the local HTTP bonus once the core workflow passes. | Extract the ZIP and run the evaluator commands from the extracted project. |

## Decisions fixed before evaluation

- Treat malignant (0) as the positive class for error analysis. Keep all 30 features in sklearn order.
- Choose between the two learned classifiers by the fewest pooled out-of-fold malignant misses, equivalent to the highest pooled malignant recall on the shared folds. Break ties with the higher mean macro F1. Use the listed order if both values tie.
- Keep each fitted preprocessing step inside its pipeline. Use logistic regression with a standard scaler and 1,000 maximum iterations. Use passthrough preprocessing for the dummy and forest.
- Use the classifier's default decision rule, corresponding to a probability cutoff of 0.5 for the learned binary classifiers. Report the frozen result even if a PRD target is missed.
- Save the first test row in split order as the CLI example after evaluation. The example contains only public dataset measurements.
