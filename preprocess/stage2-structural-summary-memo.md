# Structural Text Summary Preparation Memo

This stage builds a structural text summary for each patient clip. It starts from the raw longitudinal table, the dynamic change table, and the static severity table, then merges them by `Name` and `PTID`. For each sample, the script formats demographics, diagnosis history, raw cognitive and MRI values, Visit 3 static severity, and longitudinal change into one structured prompt. It also adds hidden Visit 3→4 supervision for training. The final outputs are written to `patient_prompts.jsonl`, with a small text sample file for quick inspection.
