import torch
import yaml
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# === 全局缓存 ===
_tokenizer = None
_model = None
_config = None


def load_config(config_path: str = "./scripts/config.yaml"):
    """加载配置文件"""
    global _config
    if _config is not None:
        return _config
    with open(config_path, "r", encoding="utf-8") as f:
        _config = yaml.safe_load(f)
    return _config


def init_model():
    """初始化基础模型 + LoRA 权重，仅执行一次"""
    global _tokenizer, _model, _config

    if _tokenizer is not None and _model is not None:
        return _tokenizer, _model

    config = load_config()
    base_path = config["chat_root_model_path"]
    lora_path = config["chat_lora_model_path"]

    print(f"[INFO] 正在加载基础模型：{base_path}")
    _tokenizer = AutoTokenizer.from_pretrained(
        base_path,
        trust_remote_code=True
    )

    print(f"[INFO] 正在加载 LoRA 权重：{lora_path}")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_path,
        dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )

    # === 应用 LoRA 适配器 ===
    _model = PeftModel.from_pretrained(base_model, lora_path)
    _model.eval()

    print("[INFO] 模型加载完成 ✅")
    return _tokenizer, _model


def make_response(user_input: str, history: list[str] = None):
    """根据输入与历史上下文生成模型回复"""
    tokenizer, model = init_model()
    config = load_config()
    history = history or []

    max_turns = config.get("max_conversation_turns", 10)
    max_new_tokens = config.get("max_new_token", 1024)

    # 构建上下文 Prompt
    prompt = ""
    for u, a in history[-max_turns:]:
        prompt += f"user:{u}\nassistant:{a}\n"
    prompt += f"user:{user_input}\nassistant:"

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            top_p=0.9,
            temperature=0.8
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # 截取助手回复部分
    if "assistant:" in response:
        response = response.split("assistant:")[-1].strip()

    return response
