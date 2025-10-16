# 💬 Chat Manbo-离线大语言模型聊天助手

> 一个基于 **PyQt5** 图形界面的离线大语言模型聊天程序

---

## 🚀 项目简介

本项目实现了一个离线可运行的聊天应用：

* 模型采用Qwen2.5系列模型，使用7B模型在多轮问答、日常聊天和心理咨询数据集上进行LoRA微调；

- 采用软标签模型蒸馏，在7B模型上生成问题答案，蒸馏到0.5B模型上，适合低显存环境部署；
- 完全离线运行，推理均在本地完成，目前支持简单的多轮问答；

---

## ⚙️ Setup

1. 配置运行环境；

   > pip install -r requirements.txt

2. 下载相关模型源文件，[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)模型，[情感分析]([tabularisai/multilingual-sentiment-analysis · Hugging Face](https://huggingface.co/tabularisai/multilingual-sentiment-analysis))模型；将模型文件移至对应文件夹，并修改config.yaml文件；

3. 主文件为chat_app.py；

   > python chat_app.py

---

## 🧩 界面示意

<img src="./chat_manbo.png" style="zoom:75%;" />

---

## 📜 License

本项目仅供个人学习与研究使用， 请遵守所使用模型及依赖库的开源协议。