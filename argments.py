import argparse
from pathlib import Path
from transformers import SchedulerType

HOME_DIR = Path.home()
DATA_HOME_DIR = Path.home()

DATASET_NAME = "ChinKazCLIR"

ADJ_ITEM_NUM = 3

def get_args():
    parser = argparse.ArgumentParser(description="Combined arguments for logging, model, and training")
    
    # Logging arguments
    parser.add_argument(
        "--log_dir",
        type=str,
        default=str(HOME_DIR / 'logs'),
        help="日志存放文件夹"
    )

    # Model arguments
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default=str(HOME_DIR / 'models' / 'models--bert-base-multilingual-uncased'),
        help="文本编码器"
    )
    parser.add_argument("--adj_item_num", type=int, default=ADJ_ITEM_NUM, help="相邻实体数量")
    parser.add_argument("--ei_align", action="store_true", help="实体信息对齐")
    parser.add_argument("--ei_aggre", action="store_true", help="实体信息聚合")
    parser.add_argument("--qk_fusion", action="store_true", help="查询知识融合")
    parser.add_argument("--cl_weight", type=float, default=0.3, help="对比学习权重系数")
    parser.add_argument(
        "--trust_remote_code",
        type=bool,
        default=False,
        help=(
            "Whether or not to allow for custom models defined on the Hub in their own modeling files. This option "
            "should only be set to `True` for repositories you trust and in which you have read the code, as it will "
            "execute code present on the Hub on your local machine."
        ),
    )
    parser.add_argument(
        "--use_slow_tokenizer",
        action="store_true",
        help="If passed, will use a slow tokenizer (not backed by the 🤗 Tokenizers library).",
    )

    # Training arguments
    parser.add_argument(
        "--experiment_name",
        type=str,
        default="n_n_n",
        help=(
            "A name for the experiment. If specified, the experiment name will be appended to the output directory. train_n_n_n or test_n_n_n"
            "type_adj_num_n: n = 1 2 3 4 5 6 7 相邻实体数量的消融实验"
            "type_module_1: ei_align=False,   ei_aggre=False, qk_fusion=False"
            "type_module_2: ei_align=True,    ei_aggre=False, qk_fusion=False"
            "type_module_3: ei_align=False,   ei_aggre=True,  qk_fusion=False"
            "type_module_4: ei_align=True,    ei_aggre=True,  qk_fusion=False"
            "type_module_5: ei_align=False,   ei_aggre=True,  qk_fusion=True"
            "type_module_6: ei_align=True,    ei_aggre=True,  qk_fusion=True"
            "type_loss_coefficient: loss系数 控制实体信息聚合模块和知识图谱对齐模块的权重 [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]"

        )
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(DATA_HOME_DIR.parent / 'model_output' / 'kiclir' / DATASET_NAME),
        help="Where to store the final model."
    )
    parser.add_argument(
        "--model_state_dict_path",
        type=str,
        default=str(DATA_HOME_DIR.parent / 'model_output' / 'kiclir' / DATASET_NAME),
        help="加载训练好的权重"
    )
    parser.add_argument(
        "--train_dataset_name_or_path",
        type=str,
        default=str(DATA_HOME_DIR / 'kiclir' / DATASET_NAME / 'train' / f'train_dataset_with_{ADJ_ITEM_NUM}_adj_item.jsonl'),
        help="训练数据集"
    )
    parser.add_argument(
        "--test_dataset_name_or_path",
        type=str,
        default=str(DATA_HOME_DIR / 'kiclir' / DATASET_NAME / 'test' / f'test_dataset_with_{ADJ_ITEM_NUM}_adj_item.jsonl'),
        help="测试数据集"
    )
    parser.add_argument(
        "--validation_dataset_name_or_path",
        type=str,
        default=str(DATA_HOME_DIR / 'kiclir' / DATASET_NAME / 'validation' / f'validation_dataset_with_{ADJ_ITEM_NUM}_adj_item.jsonl'),
        help="测试数据集"
    )
    parser.add_argument(
        "--test_qrels_file",
        type=str,
        default=str(DATA_HOME_DIR / 'kiclir' / DATASET_NAME / 'test' / 'base_test_qrels.csv'),
        help="测评时使用的 qrels 文件"
    )
    parser.add_argument(
        "--validation_qrels_file",
        type=str,
        default=str(DATA_HOME_DIR / 'kiclir' / DATASET_NAME / 'validation' / 'base_validation_qrels.csv'),
        help="测评时使用的 qrels 文件"
    )
    parser.add_argument(
        "--docstore_file",
        type=str,
        default=None,
        help="CKIRD 数据集 测评时使用的 文档库 文件"
    )
    parser.add_argument(
        "--measure_result_path",
        type=str,
        default=str(HOME_DIR / 'measure_results'),
        help="测评时使用的 qrels 文件"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子 保证实验的可复现性"
    )
    parser.add_argument("--batch_size", type=int, default=8, help="批量大小")
    parser.add_argument("--num_train_epochs", type=int, default=16, help="Total number of training epochs to perform.")
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-5,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument("--weight_decay", type=float, default=0.001, help="Weight decay to use.")
    parser.add_argument(
        "--lr_scheduler_type",
        type=SchedulerType,
        default="linear",
        help="The scheduler type to use.",
        choices=["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"],
    )
    parser.add_argument(
        "--num_warmup_steps", type=int, default=0, help="Number of steps for the warmup in the lr scheduler."
    )

    parser.add_argument(
        "--checkpointing_steps",
        type=str,
        default='epoch',
        help="Whether the various states should be saved at the end of every n steps, or 'epoch' for each epoch. 是否应该在每n步结束时保存各种状态 或者在每个 epoch 末尾保存 ",
    )

    args = parser.parse_args()
    return args