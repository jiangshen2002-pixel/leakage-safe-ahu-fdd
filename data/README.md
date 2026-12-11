# Data

The pipeline expects six files under
`$ENB_ROOT/04_data_processed_frozen/enb110d_revision_clean_v1_1/`.
Only the two small files are included in this repository.

| File | Contents | Included | SHA-256 |
|---|---|---|---|
| `X_windows_raw_balanced.npy` | 58,484 × 12 × 110 float32 window array (about 300 MB) | No | `de5ed532d43914bb3c0bfca0676148cebb263b86097f8b9edcf533a7c0ab6009` |
| `y_labels_balanced.npy` | 58,484 binary labels (normal / fault) | No | `ef609a65b53a6bab87e08c6f3ef8a80e7d1efc10a60022474726ce20cc62a6a7` |
| `window_metadata_balanced.csv` | Domain, file, group and time index of each window | No | `6c42ce13b29b3f8c833c2268745fcaf1c759ad7ae3a618f2a07611d17b7de8e9` |
| `window_metadata_with_strict_splits.csv` | Metadata plus train / val / test / gap / external split labels | No | `b231501a643cfe031370ab23fe7aafa1ea578546e8cff75916053e317fe6a6c3` |
| `feature_names_balanced.csv` | The 110 canonical feature names | Yes | `850e0dd19fdb8452670b3932d946c0b59cb2be6818a57d742447244a349c286f` |
| `internal_train_only_imputation_medians.csv` | Imputation medians fitted on internal training data only | Yes | `905db7a0ac543fa428f0bd385cf2bced6f5c0955231dd09d99edba39ed2fac28` |

The pipeline refuses to run if the array hashes do not match `code/config.json`.

**Source records:** Ghalamsiah, N., Wen, J., Li, G., Chen, Y., Lu, X., Fu, Y., Chu, M., & O'Neill, Z. (2026). Labeled datasets for air handling units operating in faulted and fault-free states. *Scientific Data*, 13, 15. https://doi.org/10.1038/s41597-025-06179-y.

The source files, canonical feature mapping and cleaning steps (including the HIL sentinel value −123,456) are described in Section 3 of the paper.

**Access to the processed arrays:** available from the author on request (jiangshenoffer1@outlook.com).
