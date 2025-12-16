# 基于图信息聚合的中哈跨语言重排序（GIIM）

**GIIM**（图信息集成方法）是一种用于中文-哈萨克语跨语言信息检索（CLIR）的新颖方法，通过利用多语言知识图谱（MLKG）来弥合中文查询和哈萨克语文档之间的语义鸿沟。

## 方法

![GIIM框架](./imgs/GIIM.png)


## 数据集

- 我们自建的一个新的中哈段落检索数据集 CKIRD
  > 如需获取CKIRD数据集，请联系论文作者。
- 公开数据集 CLIRMatrix
- 知识库 Wikidata


## 环境依赖

- Python 3.10+
- PyTorch 2.0+
- Transformers 4.0+
- [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/en/latest/)
- ir_datasets
- ir-measures>=0.2.0

## 代码结构

```shell
Rerank_GIIM/
├─ argments.py				# CLI 参数定义
├─ criteria.py				# 自定义损失函数
├─ data.py					# Dataset & DataCollator
├─ model.py					# MyModel（BERT + GCN + QK fusion + classifier + loss）
├─ utils.py					# 工具函数
├─ train_for_ckird.py		# CKIRD 训练脚本
├─ train_for_clirmatrix.py	# CLIRMatrix 训练脚本（ir_datasets）
├─ test_for_ckird.py		# CKIRD 测试脚本
├─ test_for_clirmatrix.py	# CLIRMatrix 测试脚本
├─ README.md				# 英文说明
├─ README_zh.md				# 中文说明
├─ datasets/				# 数据集存放位置
├─ logs/					# 默认日志保存目录（由 --log_dir 控制）
└─  models/
  └─ load_model.py			# 缓存 / 下载预训练模型的示例脚本
```

## 训练与测试

### 数据格式

- `query_id`: 查询唯一 ID
- **`q_item_qid`**: 查询对应主实体在知识库/表中的 ID（字符串），用于链接 KG 或外部实体资源。
- **`query`**: 查询文本（中文）。
- **`q_item_info`**: 查询主实体的元信息（对象），包含四个字段：
    - **`label_zh`**: 中文实体名称（字符串）。
    - **`label_kk`**: 哈语实体名称（字符串）。
    - **`description_zh`**: 中文实体描述（字符串）。
    - **`description_kk`**: 哈语实体描述（字符串）。
- **`adj_item_info`**: 相邻/相关实体信息（对象，字段为列表），每个子字段为列表 of strings：
    - **`label_zh`**, **`label_kk`**：相邻实体名称列表。
    - **`description_zh`**, **`description_kk`**：相邻实体描述列表。
- **`pos_doc`**: 正例文档列表（列表 of strings）。
- **`neg_doc`**: 负例文档列表（列表 of strings）。

将 CLIRMatrix 和 CKIRD 的数据处理为下面的 ( `jsonl` ) 格式

训练

```json
{
    "query_id":"4334",
    "q_item_qid":"Q553678",
    "query":"葛洪",
    "q_item_info":{
        "label_zh":"葛洪",
        "label_kk":"Ge hong",
        "description_zh":"4世纪中国学者和哲学家",
        "description_kk":"4 ғасырдағы қытайлық ғалым және философ"
    },
    "adj_item_info":{
        "label_zh":["葛悌","作品著作權期限已屆滿","人類","葛"],
        "label_kk":["Ге Ди","туындыларға авторлық құқықтар мерзімі өтіп кеткен","адам","Ге"],
        "description_zh":["西晋人CBDB = 30855","創作者的作品版權期限已屆滿","靈長目人科人屬的物種","中文姓氏 (葛)"],
        "description_kk":["Батыс Цзинь әулетінің адамы CBDB = 30855","автордың көзі тірісінде жарияланған туындылардың авторлық құқықтарының күші жойылды","саналы адамның күнделікті атауы, гомо тұқымдасына кіретін ерекше түр","қытай тегі (葛)"]
    },
    "pos_doc":["Сақал қаған (Согэ) – 708 – 710 жылдар аралығында билік ...."],
    "neg_doc":["Линиялық тактика (Линейная тактика) — линияға түзілген ...."]
}
```

测试

```json
{
    "query_id":"25353",
    "q_item_qid":"Q570355",
    "query":"三芝區",
    "q_item_info":{
        "label_zh":"三芝區",
        "label_kk":"Санжы ауданы",
        "description_zh":"三芝區位於臺灣新北市西北部",
        "description_kk":"Жаңа Тайбэй қаласындағы аудан"
    },
    "adj_item_info":{
        "label_zh":["小观音山","八賢里","橫山里","北投區"],
        "label_kk":["Сяогуаньинь тауы","Баксиан ауылы","Хэншан ауылы","Бейтоу ауданы"],
        "description_zh":["台湾台北市和新北市的山","中華民國新北市三芝區轄下一里行政區","中華民國新北市三芝區轄下一里行政區","台灣台北市最北邊及面積第二大的行政區"],
        "description_kk":["Тайбэйдегі тау және Жаңа Тайбэй, Тайвань","Тайвань, Жаңа Тайбэй қаласы, Санжи ауданындағы ауыл","Тайвань, Жаңа Тайбэй қаласы, Санжи ауданындағы ауыл","Тайбэйдегі аудан"]
    }
}
```

### 训练

```shell
# CLIRMatrix 训练
# CLIRMatrix 的训练比 CKIRD 少一个 docstore_file 参数，因为 CLIRMatrix 的文档是通过 ir_datasets 加载的。
python train_for_clirmatrix.py \
  --experiment_name clirmatrix_ei_aggre_qk_train \
  --model_name_or_path /path/to/bert-base-multilingual-uncased \
  --train_dataset_name_or_path /path/to/train_dataset_name_or_path \
  --validation_dataset_name_or_path /path/to/validation_dataset_name_or_path \
  --validation_qrels_file /path/to/validation_qrels_file \
  --output_dir /path/to/model_output \
  --measure_result_path /path/to/measure_results \
  --batch_size 8 \
  --num_train_epochs 16 \
  --ei_align --ei_aggre --qk_fusion  \
  --cl_weight 0.3 \
  --adj_item_num 4
  

# CKIRD 训练
python train_for_ckird.py \
  --experiment_name ckird_ei_aggre_qk_train \
  --model_name_or_path /path/to/bert-base-multilingual-uncased \
  --train_dataset_name_or_path /path/to/train_dataset_name_or_path \
  --validation_dataset_name_or_path /path/to/validation_dataset_name_or_path \
  --validation_qrels_file /path/to/validation_qrels_file \
  --docstore_file /path/to/docstore_file \
  --output_dir /path/to/model_output \
  --measure_result_path /path/to/measure_results \
  --batch_size 8 \
  --num_train_epochs 16 \
  --ei_align --ei_aggre --qk_fusion  \
  --cl_weight 0.3 \
  --adj_item_num 4
```

### 评估

```shell	
# CLIRMatrix 评估
python test_for_ckird.py \
  --experiment_name clirmatrix_ei_aggre_qk_test \
  --model_name_or_path /path/to/bert-base-multilingual-uncased \
  --test_dataset_name_or_path /path/to/test_dataset_name_or_path \
  --test_qrels_file /path/to/test_qrels_file \
  --model_state_dict_path /path/to/model_output \
  --measure_result_path /path/to/measure_results \
  --batch_size 16 \
  --ei_align --ei_aggre --qk_fusion \
  --cl_weight 0.3 \
  --adj_item_num 4

# CKIRD 评估
python test_for_ckird.py \
  --experiment_name ckird_ei_aggre_qk_test \
  --model_name_or_path /path/to/bert-base-multilingual-uncased \
  --test_dataset_name_or_path /path/to/test_dataset_name_or_path \
  --test_qrels_file /path/to/test_qrels_file \
  --docstore_file /path/to/docstore_file \
  --model_state_dict_path /path/to/model_output \
  --measure_result_path /path/to/measure_results \
  --batch_size 16 \
  --ei_align --ei_aggre --qk_fusion \
  --cl_weight 0.3 \
  --adj_item_num 4
  

```



## 引用

```bibtex
@inproceedings{hu2025giim,
  title={GIIM: A Graph Information Integration Method for Chinese-Kazakh CLIR},
  author={Hu, Ping and Yang, He and Yin, Changle and Wang, Tao and Chen, Yuchao},
  booktitle={Proceedings of Machine Learning Research, ACML 2025},
  year={2025},
  organization={Xinjiang University}
}
```
