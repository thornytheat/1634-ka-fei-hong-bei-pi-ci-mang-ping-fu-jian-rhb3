PROJECT_NAME = "咖啡烘焙批次盲评复检"
ROLE = "烘焙质检领班"
MODEL_LABEL = "正态朴素贝叶斯"
TARGET = "binary"
UNIT = "概率"
ACTION_LABEL = "排入批次盲评"
RESERVE_LABEL = "台面同时排杯组"
DEFAULT_DAY = 144
DEFAULT_BUDGET = 16
REPORT_LAG = 1
GROUPS = ("洗处理单产地", "日晒单产地", "意式拼配", "低因批次")
SIGNAL_NAMES = ("development_gap", "light_gap", "dryness_distance", "roast_charge")
WATCH_FEATURE = "development_gap"
METRIC_LABEL = "Brier 分数"
FIELD_LABELS = {
    "development": "发展率 %",
    "color": "研磨色值 Agtron",
    "moisture": "生豆水分 %",
    "charge_temp": "入豆温度 ℃",
    "rest_hr": "出炉养豆 h",
    "retained": "留样量 g",
    "shipped": "已经出库",
}
FIELD_BOUNDS = {
    "development": (9, 28),
    "color": (42, 95),
    "moisture": (7.8, 14.2),
    "charge_temp": (165, 223),
    "rest_hr": (0, 75),
    "retained": (0, 170),
    "shipped": (0, 1),
}
CRITICAL_FIELDS = frozenset(("development", "retained", "shipped"))
