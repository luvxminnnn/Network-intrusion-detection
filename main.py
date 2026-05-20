import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score, confusion_matrix
from sklearn.model_selection import cross_val_score, StratifiedKFold
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import matplotlib.pyplot as plt
import seaborn as sns

RANDOM_STATE = 42
LABEL_ORDER = ["DoS", "Normal", "Probe", "R2L", "U2R"]
LABEL_TO_INT = {label: idx for idx, label in enumerate(LABEL_ORDER)}

# ==============================================================
# 1. LOAD DATA
# ==============================================================

train_url = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt"
test_url = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt"

columns = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
    'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
    'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations',
    'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login',
    'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate',
    'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
    'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
    'dst_host_same_srv_rate', 'dst_host_diff_srv_rate',
    'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate',
    'dst_host_serror_rate', 'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
    'dst_host_srv_rerror_rate', 'class', 'level'
]

print("Loading data...")
df_train = pd.read_csv(train_url, names=columns)
df_test = pd.read_csv(test_url, names=columns)

df_train.drop(columns=['level'], inplace=True)
df_test.drop(columns=['level'], inplace=True)

print(f"Training set: {df_train.shape[0]} records, {df_train.shape[1]} columns")
print(f"Test set:     {df_test.shape[0]} records, {df_test.shape[1]} columns")

# ==============================================================
# 2. ENCODE CATEGORICAL FEATURES
# ==============================================================

df_full = pd.concat([df_train, df_test], ignore_index=True)

cat_cols = ['protocol_type', 'service', 'flag']
label_encoders = {}

for col in cat_cols:
    le = LabelEncoder()
    df_full[col] = le.fit_transform(df_full[col].astype(str))
    label_encoders[col] = le

# ==============================================================
# 3. MAP ATTACKS TO 5 CATEGORIES
# ==============================================================

category_map = {
    'normal': 'Normal',
    # DoS
    'neptune': 'DoS', 'back': 'DoS', 'land': 'DoS', 'pod': 'DoS',
    'smurf': 'DoS', 'teardrop': 'DoS', 'mailbomb': 'DoS', 'apache2': 'DoS',
    'processtable': 'DoS', 'udpstorm': 'DoS', 'worm': 'DoS',
    # Probe
    'satan': 'Probe', 'ipsweep': 'Probe', 'nmap': 'Probe', 'portsweep': 'Probe',
    'mscan': 'Probe', 'saint': 'Probe',
    # R2L
    'warezclient': 'R2L', 'guess_passwd': 'R2L', 'ftp_write': 'R2L',
    'imap': 'R2L', 'phf': 'R2L', 'multihop': 'R2L', 'warezmaster': 'R2L',
    'spy': 'R2L', 'xlock': 'R2L', 'xsnoop': 'R2L', 'snmpguess': 'R2L',
    'snmpgetattack': 'R2L', 'httptunnel': 'R2L', 'sendmail': 'R2L', 'named': 'R2L',
    # U2R
    'buffer_overflow': 'U2R', 'loadmodule': 'U2R', 'rootkit': 'U2R',
    'perl': 'U2R', 'sqlattack': 'U2R', 'xterm': 'U2R', 'ps': 'U2R'
}

df_full['category'] = df_full['class'].map(category_map)

if df_full['category'].isna().any():
    unknown_classes = sorted(df_full.loc[df_full['category'].isna(), 'class'].unique().tolist())
    raise ValueError(f"Unmapped labels found in the dataset: {unknown_classes}")

# ==============================================================
# 4. PREPARE FEATURES AND LABELS
# ==============================================================

df_full.drop(columns=['num_outbound_cmds', 'class'], inplace=True)

train_len = len(df_train)
df_train_processed = df_full.iloc[:train_len].copy()
df_test_processed = df_full.iloc[train_len:].copy()

X_train = df_train_processed.drop(columns=['category'])
y_train = df_train_processed['category']

X_test = df_test_processed.drop(columns=['category'])
y_test = df_test_processed['category']

print(f"\nFeatures: {X_train.shape[1]}")
print("\nTraining set class distribution:")
print(y_train.value_counts())
print("\nTest set class distribution:")
print(y_test.value_counts())

y_train_enc = y_train.map(LABEL_TO_INT).astype(int)
y_test_enc = y_test.map(LABEL_TO_INT).astype(int)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# ==============================================================
# MODEL 1 — BASELINE RANDOM FOREST
# ==============================================================

print("\n=== MODEL 1: RandomForest (baseline) ===")

model1 = RandomForestClassifier(
    random_state=RANDOM_STATE,
    n_jobs=-1
)

cv1 = cross_val_score(model1, X_train, y_train_enc, cv=cv, scoring='f1_macro')
print(f"CV F1: {cv1.mean():.4f} +/- {cv1.std():.4f}")

model1.fit(X_train, y_train_enc)
y_pred1_enc = model1.predict(X_test)

print(classification_report(
    y_test_enc,
    y_pred1_enc,
    labels=list(range(len(LABEL_ORDER))),
    target_names=LABEL_ORDER,
    zero_division=0
))
print("Test F1:", f1_score(y_test_enc, y_pred1_enc, average='macro'))

print("\n=== Confusion Matrix (Model 1) ===")

cm1 = confusion_matrix(y_test_enc, y_pred1_enc, labels=list(range(len(LABEL_ORDER))))

plt.figure(figsize=(6, 5))
sns.heatmap(cm1, annot=True, fmt="d", cmap="Blues",
            xticklabels=LABEL_ORDER, yticklabels=LABEL_ORDER)

plt.title("Model 1: RandomForest (baseline)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("cm_model1.png", dpi=150)
plt.show()

# ==============================================================
# MODEL 2 — RANDOM FOREST WITH CLASS WEIGHTS
# ==============================================================

print("\n=== MODEL 2: RandomForest (balanced) ===")

model2 = RandomForestClassifier(
    class_weight="balanced",
    random_state=RANDOM_STATE,
    n_jobs=-1
)

cv2 = cross_val_score(model2, X_train, y_train_enc, cv=cv, scoring='f1_macro')
print(f"CV F1: {cv2.mean():.4f} +/- {cv2.std():.4f}")

model2.fit(X_train, y_train_enc)
y_pred2_enc = model2.predict(X_test)

print(classification_report(
    y_test_enc,
    y_pred2_enc,
    labels=list(range(len(LABEL_ORDER))),
    target_names=LABEL_ORDER,
    zero_division=0
))
print("Test F1:", f1_score(y_test_enc, y_pred2_enc, average='macro'))

print("\n=== Confusion Matrix (Model 2) ===")

cm2 = confusion_matrix(y_test_enc, y_pred2_enc, labels=list(range(len(LABEL_ORDER))))

plt.figure(figsize=(6, 5))
sns.heatmap(cm2, annot=True, fmt="d", cmap="Blues",
            xticklabels=LABEL_ORDER, yticklabels=LABEL_ORDER)

plt.title("Model 2: RandomForest (balanced)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("cm_model2.png", dpi=150)
plt.show()

# ==============================================================
# MODEL 3 — SMOTE + XGBOOST
# ==============================================================

print("\n=== MODEL 3: SMOTE + XGBoost ===")

model3 = ImbPipeline(steps=[
    ("smote", SMOTE(random_state=RANDOM_STATE)),
    ("xgb", XGBClassifier(
        n_estimators=400,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        gamma=1,
        min_child_weight=3,
        random_state=RANDOM_STATE,
        eval_metric='mlogloss',
        objective='multi:softprob',
        num_class=len(LABEL_ORDER),
        tree_method='hist',
        n_jobs=-1
    ))
])

cv3 = cross_val_score(model3, X_train, y_train_enc, cv=cv, scoring='f1_macro')
print(f"CV F1: {cv3.mean():.4f} +/- {cv3.std():.4f}")

model3.fit(X_train, y_train_enc)
y_pred3_enc = model3.predict(X_test)

print(classification_report(
    y_test_enc,
    y_pred3_enc,
    labels=list(range(len(LABEL_ORDER))),
    target_names=LABEL_ORDER,
    zero_division=0
))
print("Test F1:", f1_score(y_test_enc, y_pred3_enc, average='macro'))


# ==============================================================

print("\n=== Confusion Matrix (Final Model: SMOTE + XGBoost) ===")

cm = confusion_matrix(
    y_test_enc,
    y_pred3_enc,
    labels=list(range(len(LABEL_ORDER)))
)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=LABEL_ORDER,
    yticklabels=LABEL_ORDER
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix (SMOTE + XGBoost)")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()