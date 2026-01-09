## Appendix A – AI Tools Used

During this project, I used AI tools as learning and support assistants.

**Tools used:** ChatGPT (OpenAI) for debugging help, explanations of scikit-learn pipelines, refactoring suggestions, and documentation support; Claude (Anthropic) for code-quality suggestions and report-structure feedback. No other AI tools (e.g., GitHub Copilot) were used.

**How AI helped:** These tools helped me clarify and implement course concepts such as data leakage prevention ("fit on train, transform on test" in a Pipeline/ColumnTransformer), model comparison and interpretability, evaluation metrics, and reproducibility practices. They helped me double-check the correctness of my train/test split approach, review my implementation of train-only preprocessing, and suggest additional guards to detect potential leakage.

**What AI did not do:** AI did not generate the entire project end-to-end. The methodological design and key decisions were mine, including identifying the leakage issue, choosing the two-task approach (Pre-exam vs Post-exam), defining the targets (final_grade and pass_fail ≥ 60), selecting the three models, and interpreting the results. There was no blind copy-pasting: every AI suggestion was reviewed and adapted to my specific codebase.

**Verification:** All AI-assisted changes were validated by running `python main.py` and `pytest -q`.

**Example interactions:** For instance, I asked ChatGPT "How do I implement a ColumnTransformer that applies OneHotEncoder to categorical features and StandardScaler to numeric features, ensuring it's fit only on training data?" and Claude "Can you review my train_test_preprocess function to ensure there's no data leakage? I'm calling fit_transform on X_train and transform on X_test."

**Academic integrity:** I understand every line of submitted code and can explain and justify the implementation choices and results.