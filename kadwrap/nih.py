# NIH ChestX-ray14 constants shared by our scripts.

# # the 14 findings as spelled in Data_Entry_2017_v2020.csv "Finding Labels" (plus "No Finding")
NIH_FINDINGS = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
                "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"]
NO_FINDING = "No Finding"

# # KAD's label order and query texts for ChestX-ray14
# # (external/KAD/A3_CLIP/test_chestxray14.py:105 and engine/train_fg.py:189), mapped to the NIH names
KAD_CXR14_QUERIES = ["atelectasis", "cardiomegaly", "pleural effusion", "infiltration", "lung mass", "lung nodule",
                     "pneumonia", "pneumothorax", "consolidation", "edema", "emphysema", "fibrosis",
                     "pleural thicken", "hernia"]
KAD_TO_NIH = dict(zip(KAD_CXR14_QUERIES,
                      ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
                       "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening",
                       "Hernia"]))


def split_labels(s):
    # # "A|B" -> ["A", "B"]
    return [x.strip() for x in str(s).split("|") if x.strip()]
