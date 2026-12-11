"""Zentrale Schwellenwerte und Standardparameter der generischen Pipeline."""

# Corpus-Audit-Schwellenwerte (audit.py)
PHASE_SKEW_THRESHOLD = 0.80
MAX_SOURCE_SHARE_THRESHOLD = 0.40
MODEL_FIT_NON_DIR_THRESHOLD = 0.40
TEST_TYPE_INFLATION_RATIO = 1.5
MIN_GROUP_SIZE_FOR_WARNING = 5
MIN_DUP_QUOTE_LEN = 40

# Konfigurations-Validierung (config_loader.py)
DB_ASYMMETRY_WARNING_RATIO = 5.0
JOINT_HYPOTHESIS_MARKERS = ("interaktion", "interaction", "joint", "kombiniert", "combined")

# Robustheit & Sampling (bayes_3h.py, merge.py, cli.py)
DEFAULT_MAX_PER_STUDY = 3
SPOT_CHECK_SEED = 42
