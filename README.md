# Graph Information Integration Method for Chinese–Kazakh Cross-Lingual Reranking (GIIM)

GIIM (Graph Information Integration Method) is a novel approach for Chinese–Kazakh cross-lingual information retrieval (CLIR). It leverages a multilingual knowledge graph (MLKG) to bridge the semantic gap between Chinese queries and Kazakh documents.

## Method

![GIIM framework](./imgs/GIIM.png)

## Datasets

- CKIRD: a new Chinese–Kazakh paragraph retrieval dataset (contact the authors to obtain).
- CLIRMatrix (public dataset).
- Knowledge base: Wikidata.

## Requirements

- Python 3.10+
- PyTorch 2.0+
- Transformers 4.0+
- PyTorch Geometric
- ir_datasets
- ir-measures>=0.2.0

## Project Structure

```
Rerank_GIIM/
├─ argments.py                # CLI argument definitions
├─ criteria.py                # Custom loss functions
├─ data.py                    # Dataset & DataCollator
├─ model.py                   # Model (BERT + GCN + QK fusion + classifier + loss)
├─ utils.py                   # Utility functions
├─ train_for_ckird.py         # Training script for CKIRD
├─ train_for_clirmatrix.py    # Training script for CLIRMatrix (ir_datasets)
├─ test_for_ckird.py          # Testing script for CKIRD
├─ test_for_clirmatrix.py     # Testing script for CLIRMatrix
├─ README.md                  # English documentation (this file)
├─ README_zh.md               # Chinese documentation
├─ datasets/                  # Dataset files
├─ logs/                      # Default log directory (controlled by --log_dir)
└─ models/
   └─ load_model.py           # Example script for caching/downloading pretrained models
```

## Data Format

Train / test examples should be in jsonl format with fields as described.

Common fields:
- query_id: unique query ID (string)
- q_item_qid: main entity QID linked to the query (string)
- query: query text (Chinese)
- q_item_info: main entity meta info (object) with:
  - label_zh: entity name in Chinese (string)
  - label_kk: entity name in Kazakh (string)
  - description_zh: entity description in Chinese (string)
  - description_kk: entity description in Kazakh (string)
- adj_item_info: adjacent/related entities (object with lists of strings):
  - label_zh, label_kk, description_zh, description_kk
- pos_doc: list of positive documents (list of strings)
- neg_doc: list of negative documents (list of strings)

Example (training):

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

Example (testing):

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

## Training

CLIRMatrix training (no docstore_file since documents are loaded via ir_datasets):

```shell
python train_for_clirmatrix.py \
  --experiment_name clirmatrix_ei_aggre_qk_train \
  --model_name_or_path /path/to/bert-base-multilingual-uncased \
  --train_dataset_name_or_path /path/to/train_dataset \
  --validation_dataset_name_or_path /path/to/validation_dataset \
  --validation_qrels_file /path/to/validation_qrels \
  --output_dir /path/to/output \
  --measure_result_path /path/to/measure_results \
  --batch_size 8 \
  --num_train_epochs 16 \
  --ei_align --ei_aggre --qk_fusion \
  --cl_weight 0.3 \
  --adj_item_num 4
```

CKIRD training:

```shell
python train_for_ckird.py \
  --experiment_name ckird_ei_aggre_qk_train \
  --model_name_or_path /path/to/bert-base-multilingual-uncased \
  --train_dataset_name_or_path /path/to/train_dataset \
  --validation_dataset_name_or_path /path/to/validation_dataset \
  --validation_qrels_file /path/to/validation_qrels \
  --docstore_file /path/to/docstore_file \
  --output_dir /path/to/output \
  --measure_result_path /path/to/measure_results \
  --batch_size 8 \
  --num_train_epochs 16 \
  --ei_align --ei_aggre --qk_fusion \
  --cl_weight 0.3 \
  --adj_item_num 4
```

## Evaluation / Testing

CLIRMatrix test (example):

```shell
python test_for_ckird.py \
  --experiment_name clirmatrix_ei_aggre_qk_test \
  --model_name_or_path /path/to/bert-base-multilingual-uncased \
  --test_dataset_name_or_path /path/to/test_dataset \
  --test_qrels_file /path/to/test_qrels \
  --model_state_dict_path /path/to/model_checkpoint \
  --measure_result_path /path/to/measure_results \
  --batch_size 16 \
  --ei_align --ei_aggre --qk_fusion \
  --cl_weight 0.3 \
  --adj_item_num 4
```

CKIRD test (example):

```shell
python test_for_ckird.py \
  --experiment_name ckird_ei_aggre_qk_test \
  --model_name_or_path /path/to/bert-base-multilingual-uncased \
  --test_dataset_name_or_path /path/to/test_dataset \
  --test_qrels_file /path/to/test_qrels \
  --docstore_file /path/to/docstore_file \
  --model_state_dict_path /path/to/model_checkpoint \
  --measure_result_path /path/to/measure_results \
  --batch_size 16 \
  --ei_align --ei_aggre --qk_fusion \
  --cl_weight 0.3 \
  --adj_item_num 4
```

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{hu2025giim,
  title={GIIM: A Graph Information Integration Method for Chinese-Kazakh CLIR},
  author={Hu, Ping and Yang, He and Yin, Changle and Wang, Tao and Chen, Yuchao},
  booktitle={Proceedings of Machine Learning Research, ACML 2025},
  year={2025},
  organization={Xinjiang University}
}
```
