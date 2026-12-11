import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "readmit_30"
GROUP = "patient_nbr"
EXCLUDE_DISCHARGE = [11, 13, 14, 19, 20, 21]

MED_COLS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
            "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
            "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
            "examide", "citoglipton", "insulin", "glyburide-metformin",
            "glipizide-metformin", "glimepiride-pioglitazone",
            "metformin-rosiglitazone", "metformin-pioglitazone"]

# num_lab_procedures is close to symmetric and number_diagnoses is capped at 9,
# so a log only distorts them. See the Exploration notebook.
LOG_COLS = ["time_in_hospital", "num_procedures", "num_medications",
            "number_outpatient", "number_emergency", "number_inpatient",
            "prior_visits", "prior_acute_visits", "meds_per_day", "labs_per_day",
            "n_meds_active", "n_meds_changed", "age_x_inpatient", "los_x_diagnoses"]

VISIT_COLS = ["number_outpatient", "number_emergency", "number_inpatient"]
MAX_DIAGNOSES = 9

# diag1_nat_err only recodes the circulatory and respiratory diag_1 groups,
# so it is off by default. A missing value means a neutral ratio of 1.0.
EXTERNAL_NUMERIC = ["diag1_nat_err"]

RENAL_CODES = ("585", "403")
HEART_FAILURE_CODES = ("428",)


def load_raw(path):
    return pd.read_csv(path, na_values="?", low_memory=False)


def clean_and_label(df):
    df = df[~df["discharge_disposition_id"].isin(EXCLUDE_DISCHARGE)].copy()
    df = df[df["gender"] != "Unknown/Invalid"]
    df[TARGET] = (df["readmitted"] == "<30").astype(int)
    return df.drop(columns=["readmitted"]).reset_index(drop=True)


def split_by_patient(df, test_size=0.2, seed=42):
    n_splits = int(round(1 / test_size))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tr, te = next(sgkf.split(df, df[TARGET], groups=df[GROUP]))
    return df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)


def icd9_group(code):
    if pd.isna(code):
        return "Missing"
    c = str(code)
    if c.startswith(("V", "E")):
        return "Other"
    if c.startswith("250"):
        return "Diabetes"
    try:
        n = float(c)
    except ValueError:
        return "Other"
    if 390 <= n < 460 or int(n) == 785: return "Circulatory"
    if 460 <= n < 520 or int(n) == 786: return "Respiratory"
    if 520 <= n < 580 or int(n) == 787: return "Digestive"
    if 580 <= n < 630 or int(n) == 788: return "Genitourinary"
    if 800 <= n < 1000: return "Injury"
    if 710 <= n < 740: return "Musculoskeletal"
    if 140 <= n < 240: return "Neoplasms"
    return "Other"


ADMIT_TYPE = {1: "Emergency", 2: "Urgent", 3: "Elective", 7: "Emergency"}
ADMIT_SRC = {1: "Referral", 2: "Referral", 3: "Referral", 4: "Transfer", 5: "Transfer",
             6: "Transfer", 10: "Transfer", 18: "Transfer", 22: "Transfer", 25: "Transfer",
             7: "ER"}
DISCHARGE = {1: "Home", 6: "HomeHealth", 8: "HomeHealth", 3: "SNF", 4: "SNF", 24: "SNF",
             2: "OtherInst", 5: "OtherInst", 23: "OtherInst", 22: "Rehab", 7: "AMA",
             28: "Psych", 18: "Unknown", 25: "Unknown", 26: "Unknown"}


class FeatureEngineer(BaseEstimator, TransformerMixin):

    def __init__(self, top_specialties=10, add_interactions=True, group_diagnoses=True,
                 keep_payer=True, keep_med_detail=False, log_counts=True,
                 clip_quantile=0.99, add_dx_flags=True, keep_external=False,
                 keep_demographics=False):
        self.top_specialties = top_specialties
        self.add_interactions = add_interactions
        self.group_diagnoses = group_diagnoses
        self.keep_payer = keep_payer
        self.keep_med_detail = keep_med_detail
        self.log_counts = log_counts
        self.clip_quantile = clip_quantile
        self.add_dx_flags = add_dx_flags
        self.keep_external = keep_external
        self.keep_demographics = keep_demographics

    def fit(self, X, y=None):
        spec = X["medical_specialty"].fillna("Missing").value_counts()
        self.specialties_ = list(spec.drop("Missing", errors="ignore").index[: self.top_specialties])
        self.med_cols_ = [c for c in MED_COLS if c in X and X[c].nunique() > 1]
        if self.clip_quantile is not None:
            self.visit_caps_ = X[VISIT_COLS].quantile(self.clip_quantile).to_dict()
        else:
            self.visit_caps_ = {}
        return self

    def transform(self, X):
        X = X.copy()
        for c, cap in self.visit_caps_.items():
            X[c] = X[c].clip(upper=cap)
        X["number_diagnoses"] = X["number_diagnoses"].clip(upper=MAX_DIAGNOSES)
        out = pd.DataFrame(index=X.index)
        for c in ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
                  "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]:
            out[c] = X[c]
        out["age_mid"] = X["age"].str.extract(r"\[(\d+)-")[0].astype(float) + 5
        out["prior_visits"] = X["number_outpatient"] + X["number_emergency"] + X["number_inpatient"]
        out["prior_acute_visits"] = X["number_emergency"] + X["number_inpatient"]
        out["meds_per_day"] = X["num_medications"] / X["time_in_hospital"].clip(lower=1)
        out["labs_per_day"] = X["num_lab_procedures"] / X["time_in_hospital"].clip(lower=1)
        meds = X[self.med_cols_]
        out["n_meds_active"] = (meds != "No").sum(axis=1)
        out["n_meds_changed"] = meds.isin(["Up", "Down"]).sum(axis=1)
        if self.add_interactions:
            out["age_x_inpatient"] = out["age_mid"] * X["number_inpatient"]
            out["los_x_diagnoses"] = X["time_in_hospital"] * X["number_diagnoses"]
        if self.add_dx_flags:
            diags = X[["diag_1", "diag_2", "diag_3"]].astype(str)
            out["dx_renal"] = diags.apply(lambda s: s.str.startswith(RENAL_CODES)).any(axis=1).astype(int)
            out["dx_heart_failure"] = diags.apply(lambda s: s.str.startswith(HEART_FAILURE_CODES)).any(axis=1).astype(int)
        if self.keep_external:
            for c in EXTERNAL_NUMERIC:
                if c in X:
                    out[c] = X[c].astype(float).fillna(1.0)
        # Race and gender barely move the readmit rate (see Exploration), so they are off by default.
        if self.keep_demographics:
            out["race"] = X["race"].fillna("Unknown")
            out["gender"] = X["gender"]
        out["admission_type"] = X["admission_type_id"].map(ADMIT_TYPE).fillna("Unknown")
        out["admission_source"] = X["admission_source_id"].map(ADMIT_SRC).fillna("Other/Unknown")
        out["discharge"] = X["discharge_disposition_id"].map(DISCHARGE).fillna("Other")
        spec = X["medical_specialty"].fillna("Missing")
        out["specialty"] = spec.where(spec.isin(self.specialties_ + ["Missing"]), "Other")
        if self.keep_payer:
            out["payer"] = X["payer_code"].fillna("Missing")
        for d in ["diag_1", "diag_2", "diag_3"]:
            out[d] = X[d].map(icd9_group) if self.group_diagnoses else X[d].fillna("Missing").str[:3]
        out["A1Cresult"] = X["A1Cresult"].fillna("NotTested")
        out["max_glu_serum"] = X["max_glu_serum"].fillna("NotTested")
        out["change"] = X["change"]
        out["diabetesMed"] = X["diabetesMed"]
        # Insulin status is always kept; the individual oral drugs are optional.
        if "insulin" in self.med_cols_:
            out["med_insulin"] = X["insulin"]
        if self.keep_med_detail:
            for c in ["metformin", "glipizide", "glyburide", "pioglitazone", "rosiglitazone"]:
                if c in self.med_cols_:
                    out["med_" + c] = X[c]
        if self.log_counts:
            cols = [c for c in LOG_COLS if c in out]
            out[cols] = np.log1p(out[cols])
        return out


def build_preprocessor(top_specialties=10, add_interactions=True, group_diagnoses=True,
                       keep_payer=True, keep_med_detail=False, log_counts=True,
                       clip_quantile=0.99, add_dx_flags=True, keep_external=False,
                       keep_demographics=False, min_frequency=0.005,
                       impute_strategy="median"):
    fe = FeatureEngineer(top_specialties, add_interactions, group_diagnoses,
                         keep_payer, keep_med_detail, log_counts,
                         clip_quantile, add_dx_flags, keep_external,
                         keep_demographics)
    num = Pipeline([("imp", SimpleImputer(strategy=impute_strategy)),
                    ("scale", StandardScaler())])
    cat = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency,
                        sparse_output=False)
    ct = ColumnTransformer([("num", num, make_column_selector(dtype_include="number")),
                            ("cat", cat, make_column_selector(dtype_exclude="number"))],
                           verbose_feature_names_out=False)
    ct.set_output(transform="pandas")
    return Pipeline([("fe", fe), ("ct", ct)])
