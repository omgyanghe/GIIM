from pathlib import Path
from transformers import BertTokenizer, BertModel

model_path = str(Path(__file__).parent.parent / "models")

print(f"模型即将被保存在：{model_path}")

model = BertModel.from_pretrained(
    pretrained_model_name_or_path="bert-base-multilingual-uncased",
    cache_dir=model_path
)

tokenizer = BertTokenizer.from_pretrained(
    pretrained_model_name_or_path="bert-base-multilingual-uncased",
    cache_dir=model_path
)

print(model.config)
print(tokenizer)