# Human evaluation guideline (blind)

For each row read the English question (and evidence for BIRD), the SQL, and the translation.
- meaning_1to4: 4 = same meaning; 3 = minor nuance lost; 2 = meaning partly changed; 1 = wrong/unusable.
- naturalness_1to4: 4 = fluent native text; 3 = understandable, slightly unnatural; 2 = awkward; 1 = not target-language text.
- schema_value_refs_ok_yes_no: yes if every DB value / entity needed to answer is still recoverable (e.g. exact strings, numbers) and no structural information is lost.
- error_labels (semicolon-separated, empty if none): over_translation; schema_leakage; question_type_change (e.g. list→count); quantity_or_comparison_error; missing_condition; broken_match_value; other.
Do not try to guess which system produced a translation. Complete the 20 calibration rows first and discuss disagreements before the main set.
