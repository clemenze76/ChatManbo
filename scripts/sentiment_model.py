import torch
import yaml
import random
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# === 全局缓存 ===
_tokenizer = None
_model = None
_config = None


def load_config(config_path: str = "./scripts/config.yaml"):
    global _config
    if _config is not None:
        return _config
    with open(config_path, "r", encoding="utf-8") as f:
        _config = yaml.safe_load(f)
    return _config


def init_model():
    """初始化情感分析模型，仅执行一次"""
    global _tokenizer, _model, _config

    if _tokenizer is not None and _model is not None:
        return _tokenizer, _model

    config = load_config()
    sentiment_path = config["sentiment_model_path"]

    print(f"[INFO] 正在加载情感分析模型：{sentiment_path}")
    _tokenizer = AutoTokenizer.from_pretrained(sentiment_path)
    _model = AutoModelForSequenceClassification.from_pretrained(sentiment_path)
    _model.eval()

    return _tokenizer, _model


def make_sentiment_analysis(user_input: str) -> str:
    """
    对用户输入进行情感分析，返回结果字符串：
    VNeg / Neg / Neu / Pos / VPos
    """
    sentiment_map = {0: "VNeg", 1: "Neg", 2: "Neu", 3: "Pos", 4: "VPos"}

    tokenizer, model = init_model()
    inputs = tokenizer(user_input, return_tensors="pt", truncation=True, padding=True)

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        pred_id = torch.argmax(logits, dim=1).item()

    sentiment_label = sentiment_map.get(pred_id, "Neu")
    print(f"[INFO] 情感分析结果: {sentiment_label}")
    return sentiment_label
