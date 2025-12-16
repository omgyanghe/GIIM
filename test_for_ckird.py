import os
import logging
import json
from pathlib import Path
from typing import Optional, Tuple, Dict, List, Union, Any
import pandas as pd
import ir_measures
from ir_measures import *
import torch
from torch.utils.data import DataLoader
from transformers import BertTokenizer
from tqdm import tqdm
from utils import set_seed
from argments import get_args
from data import DatasetForChinKazCLIR, DataCollatorForChinKazCLIR
from model import MyModel

logger = logging.getLogger(__name__)

def calculate_avg_metrics(all_metrics: Dict[str, dict]) -> Dict[str, float]:
    # 初始化一个字典用于存储所有评测指标的总和和计数
    metrics_sums = {}
    metrics_counts = {}

    # 遍历每个epoch的数据
    for result in all_metrics.values():
        for metric, value in result.items():
            # 累加到总和中
            if metric in metrics_sums:
                metrics_sums[metric] += value
                metrics_counts[metric] += 1
            else:
                metrics_sums[metric] = value
                metrics_counts[metric] = 1

    # 计算并打印每个评测指标的平均值
    avg_results = {metric: total / metrics_counts[metric] for metric, total in metrics_sums.items()}
    return avg_results

def main():
    args = get_args()
    experiment_name = args.experiment_name

    # 命名日志文件
    log_file = os.path.join(str(Path(args.log_dir).parent / "testing_logs"), f"kiclir_{experiment_name}_testing.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S", # 这里设置时间格式
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

    # set the training seed now.
    if args.seed is not None:
        set_seed(args.seed)
    
    # ------------------------ 加载 tokenizer、model、model_config、dataset、dataloader等等 ------------------------
    tokenizer = BertTokenizer.from_pretrained(
        args.model_name_or_path,
        clean_up_tokenization_spaces=True,
        use_fast=not args.use_slow_tokenizer,
        trust_remote_code=args.trust_remote_code
    )
    
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    model = MyModel(
        model_name_or_path=args.model_name_or_path, 
        adj_item_num=args.adj_item_num,
        ei_align=args.ei_align,
        ei_aggre=args.ei_aggre,
        qk_fusion=args.qk_fusion,
        cl_weight=args.cl_weight
    ).to(device)

    test_qrels_df = pd.read_csv(
        args.test_qrels_file,
        sep='\t',
        header=None,
        encoding="utf-8",
        names=["query_id", "doc_id", "relevance"],
        dtype={"query_id": str, "doc_id": str, "relevance": int}
    )

    docstore = pd.read_json(
        args.docstore_file,
        lines=True,
        orient='records',
        encoding="utf-8",
        dtype={"docid": str, "title": str, "text": str}
    )
    docstore.columns = ["doc_id", "title", "text"]

    test_dataset = DatasetForChinKazCLIR(
        dataset_file=args.test_dataset_name_or_path,
        dataset_type='test',
        test_qrels=test_qrels_df,
        docstore=docstore
    )
    test_data_collator = DataCollatorForChinKazCLIR(tokenizer, max_len=256, training=False)
    test_dataloader = DataLoader(
        test_dataset, shuffle=False, collate_fn=test_data_collator, batch_size=args.batch_size * 2, drop_last=False
    )

    run_qrels_df = test_qrels_df.drop('relevance', axis=1, inplace=False)

    # METRICS_LIST = [R@5, R@10, RR@5, RR@10, nDCG@5, nDCG@10]
    METRICS_LIST = [
        R@1, R@5, R@10, R@20, R@50, R@100,
        AP@1, AP@5, AP@10, AP@20,
        RR@1, RR@5, RR@10, RR@20,
        nDCG@1, nDCG@5, nDCG@10, nDCG@20
    ]

    # Test!

    # 参数记录
    logger.info(f"  {experiment_name}")
    logger.info(f"  batch_size: {args.batch_size * 2}")
    logger.info(f"  知识对比学习损失的权重: {model.lambda1}")
    logger.info(f"  学习率:")
    logger.info(f"      mbert 编码器: 1e-5")
    logger.info(f"      query_knowledge_fusion: 1e-3")
    logger.info(f"      GCN: 1e-3")
    logger.info(f"      classifier: 1e-3")
    logger.info(f"  v_kg: mean pooling")
    logger.info(f"  相邻实体数量: {model.adj_item_num}")
    logger.info(f"  ei_align: {model.ei_align}")
    logger.info(f"  ei_aggre: {model.ei_aggre}")
    logger.info(f"  qk_fusion: {model.qk_fusion}")
    # -------------------------------------------------------------------------------------------------------------
    logger.info("  ***** Running test *****")
    logger.info(f"  Test num examples = {len(test_dataset)}")
    logger.info(f"  测试的设备: {device}, 设备编号: {torch.cuda.current_device()}")

    # 存储所有的测试集的评测结果
    all_test_results = {}

    # test !
    base_validation_measure_results_file = str(
        Path(args.measure_result_path) / "validation" / f"base_validation_measure_results_{experiment_name}.json"
    )
    with open(base_validation_measure_results_file, 'r') as file:
        base_validation_measure_results = json.load(file)

    # 按nDCG@5值降序排列
    sorted_base_validation_measure_results = sorted(
        base_validation_measure_results.items(), key=lambda x: x[1]['nDCG@5'], reverse=True
    )

    # 提取排名前 3 的项 键 即对应的 epoch
    # for epoch, _ in sorted_base_validation_measure_results[:3]:
    for epoch, _ in sorted_base_validation_measure_results[:1]:

        model_state_dict = str(Path(args.model_state_dict_path) / f"{experiment_name}" / f"model_state_epoch_{epoch}.pt")
        model.load_state_dict(torch.load(model_state_dict, weights_only=True))
        model.eval()

        scores = []

        for _ , batch in tqdm(enumerate(test_dataloader), total=len(test_dataloader)):
            with torch.no_grad():
                qd_batch = {k: v.to(device) for k, v in batch['qd_batch'].items()}
                ed_s_batch = {k: v.to(device) for k, v in batch['ed_s_batch'].items()}
                ed_t_batch = {k: v.to(device) for k, v in batch['ed_t_batch'].items()}

                outputs = model(
                    qd_batch=qd_batch,
                    ed_s_batch=ed_s_batch,
                    ed_t_batch=ed_t_batch
                )

                batch_socres = outputs.scores.squeeze(1).tolist()
                scores.extend(batch_socres)
        
        if len(scores) != test_qrels_df.shape[0]:
            ValueError('模型计算的 test 数据集的得分 数量上和原数据不等')

        # scores = sum(scores, [])
        run_qrels_df['score'] = scores

        results = ir_measures.calc_aggregate(METRICS_LIST, test_qrels_df, run_qrels_df)

        test_results = {}
        for metric in METRICS_LIST:
            test_results[str(metric)] = results[metric]

        logger.info(f"  ------------------------------------------------")
        logger.info(f"  epoch={epoch}的评测结果为：{test_results}")

        # 存储 run 文件
        test_run_qrels_path = str(
            Path(args.test_dataset_name_or_path).parent / "run" / f"base_test_run_for_{experiment_name}_epoch_{epoch}.csv"
        )
        run_qrels_df.to_csv(test_run_qrels_path, index=False)
        logger.info(f"  测试集的评测文件已保存在 {test_run_qrels_path}")
        logger.info(f"  ------------------------------------------------")

        all_test_results[epoch] = test_results

    # 计算并打印每个评测指标的平均值
    avg_results = calculate_avg_metrics(all_metrics=all_test_results)

    logger.info(f"  ------------------------------------------------")
    logger.info(f"  平均评测指标为: {avg_results}")
    logger.info(f"  ------------------------------------------------")

    all_test_results["avg"] = avg_results

    #  存储所有的评测指标为 json 文件
    all_test_results_path = str(Path(args.measure_result_path) / "test" / f"base_test_measure_results_{experiment_name}.json")

    with open(all_test_results_path, 'w') as f:
        json.dump(all_test_results, f, indent=4)

    logger.info(f"  测试集的评测结果以存储在: {all_test_results_path}")
    logger.info(f"  ------------------------------------------------")


if __name__ == "__main__":
    main()