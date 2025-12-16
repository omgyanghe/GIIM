import os
import logging
import json
from pathlib import Path
import pandas as pd
import ir_measures
from ir_measures import *
import torch
from torch.utils.data import DataLoader
from transformers import get_scheduler, BertTokenizer
from tqdm import tqdm
from utils import set_seed
from argments import get_args
from data import DatasetForChinKazCLIR, DataCollatorForChinKazCLIR
from model import MyModel

logger = logging.getLogger(__name__)

def main():
    args = get_args()
    experiment_name = args.experiment_name

    # 命名日志文件
    log_file = os.path.join(args.log_dir, f"kiclir_{experiment_name}_trianing.log")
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
    
    validation_qrels_df = pd.read_csv(
        args.validation_qrels_file,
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

    print("train/validation_dataset生成中ing......")
    train_dataset = DatasetForChinKazCLIR(dataset_file=args.train_dataset_name_or_path, dataset_type='train')
    validation_dataset = DatasetForChinKazCLIR(
        dataset_file=args.validation_dataset_name_or_path,
        dataset_type='test',
        test_qrels=validation_qrels_df,
        docstore=docstore
    )
    print(f"train_dataset的长度:{len(train_dataset)}")
    print(f"validation_dataset的长度:{len(validation_dataset)}")

    run_qrels_df = validation_qrels_df.drop('relevance', axis=1, inplace=False)

    # METRICS_LIST = [R@5, R@10, RR@5, RR@10, nDCG@5, nDCG@10]
    METRICS_LIST = [
        R@1, R@5, R@10, R@20, R@50, R@100,
        AP@1, AP@5, AP@10, AP@20,
        RR@1, RR@5, RR@10, RR@20,
        nDCG@1, nDCG@5, nDCG@10, nDCG@20
    ]

    train_data_collator = DataCollatorForChinKazCLIR(tokenizer, max_len=256, training=True)
    validation_data_collator = DataCollatorForChinKazCLIR(tokenizer, max_len=256, training=False)

    train_dataloader = DataLoader(
        train_dataset, shuffle=True, collate_fn=train_data_collator, batch_size=args.batch_size, drop_last=False
    )
    validation_dataloader = DataLoader(
        validation_dataset, shuffle=False, collate_fn=validation_data_collator, batch_size=args.batch_size * 2, drop_last=False
    )

    # ------------------------ Optimizer 优化器 ------------------------
    # optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=args.learning_rate)

    # 将encoder和其他模块的参数分别收集到不同的参数组，并设置weight_decay
    # if args.ei_align or args.ei_aggre or args.qk_fusion:
    if args.ei_aggre and args.qk_fusion:
        optimizer = torch.optim.AdamW([
            {'params': model.encoder.parameters(), 'lr': 1e-5, 'weight_decay': args.weight_decay},
            {'params': model.query_knowledge_fusion.parameters(), 'lr': 1e-3, 'weight_decay': args.weight_decay},
            {'params': model.gcn1.parameters(), 'lr': 1e-3, 'weight_decay': args.weight_decay},
            {'params': model.gcn2.parameters(), 'lr': 1e-3, 'weight_decay': args.weight_decay},
            {'params': model.classifier.parameters(), 'lr': 1e-3, 'weight_decay': args.weight_decay}
        ])
    elif args.ei_aggre and not args.qk_fusion:
        optimizer = torch.optim.AdamW([
            {'params': model.encoder.parameters(), 'lr': 1e-5, 'weight_decay': args.weight_decay},
            {'params': model.gcn1.parameters(), 'lr': 1e-3, 'weight_decay': args.weight_decay},
            {'params': model.gcn2.parameters(),'lr': 1e-3, 'weight_decay': args},
            {'params': model.classifier.parameters(), 'lr': 1e-3, 'weight_decay': args.weight_decay}
        ])
    else:
        optimizer = torch.optim.AdamW([
            {'params': model.encoder.parameters(), 'lr': 1e-5, 'weight_decay': args.weight_decay},
            {'params': model.classifier.parameters(), 'lr': 1e-3, 'weight_decay': args.weight_decay}
        ])
    

    # Scheduler and math around the number of training steps.
    num_update_steps_per_epoch = len(train_dataloader)
    total_train_steps = args.num_train_epochs * num_update_steps_per_epoch

    lr_scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        # warmup 的步数
        num_warmup_steps=num_update_steps_per_epoch,
        # num_warmup_steps=math.ceil(num_update_steps_per_epoch / 6),
        num_training_steps=total_train_steps,
    )

    # Train!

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
    logger.info("  ***** Running training *****")
    logger.info(f"  Train num examples = {len(train_dataset)}")
    logger.info(f"  Validation num examples = {len(validation_dataset)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Total optimization steps = {total_train_steps}")
    logger.info(f"  训练的设备: {device}, 设备编号: {torch.cuda.current_device()}")

    starting_epoch = 0
    completed_steps = 0

    # 存储所有的验证集指标
    all_validation_results = {}
    
    # 梯度累积步数
    gradient_accumulation_steps = 2

    for epoch in range(starting_epoch, args.num_train_epochs):
        # train
        model.train()
        for batch_idx, batch in enumerate(train_dataloader):
            qd_batch = {k: v.to(device) for k, v in batch['qd_batch'].items()}
            ed_s_batch = {k: v.to(device) for k, v in batch['ed_s_batch'].items()}
            ed_t_batch = {k: v.to(device) for k, v in batch['ed_t_batch'].items()}

            outputs = model(
                qd_batch=qd_batch,
                ed_s_batch=ed_s_batch,
                ed_t_batch=ed_t_batch
            )

            loss = outputs.loss
            # 梯度累积：将损失除以累积步数
            loss = loss / gradient_accumulation_steps

            loss.backward()
            completed_steps += 1
            
            # 每gradient_accumulation_steps步执行一次优化器更新
            if (batch_idx + 1) % gradient_accumulation_steps == 0:
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            if completed_steps % 50 == 0 and (batch_idx + 1) % gradient_accumulation_steps == 0:
                logger.info(
                    f"  loss: {loss * gradient_accumulation_steps:.4f},\tsteps: {completed_steps}/{total_train_steps},\tepoch: {epoch},\tlearning_rate: {lr_scheduler.get_last_lr()[0]}"
                )
            
            if completed_steps >= total_train_steps:
                break
        
        # 处理最后不足gradient_accumulation_steps的batch
        # 如果当前epoch结束时还有未更新的梯度，进行最后一次更新
        if (len(train_dataloader) % gradient_accumulation_steps) != 0:
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()
            completed_steps += 1
            logger.info(
                f"  → 处理剩余batch，执行最终优化器更新"
            )

        if epoch >= args.num_train_epochs // 2:
            # validation !
            model.eval()
            scores = []
            for _ , batch in tqdm(enumerate(validation_dataloader), total=len(validation_dataloader)):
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
            
            if len(scores) != validation_qrels_df.shape[0]:
                ValueError('模型计算的 validation 数据集的得分 数量上和原数据不等')

            # 在构建验证数据时是通过 验证集的 qrels 逐行构建的 模型也是逐个进行评测的 所以可以直接将 得分写进run_qrels_df
            # scores = sum(scores, [])
            run_qrels_df['score'] = scores
            results = ir_measures.calc_aggregate(METRICS_LIST, validation_qrels_df, run_qrels_df)

            validation_results = {}
            for metric in METRICS_LIST:
                validation_results[str(metric)] = results[metric]

            logger.info(f"  ------------------------------------------------")
            logger.info(f"  第{epoch}轮的训练完成")
            logger.info(f"  评测结果为：{validation_results}")

            all_validation_results[str(epoch)] = validation_results

            # 存储 run 文件
            validation_run_qrels_path = str(
                Path(args.validation_dataset_name_or_path).parent / "run" / f"base_validation_run_{experiment_name}_epoch_{epoch}.csv"
            )
            run_qrels_df.to_csv(validation_run_qrels_path, index=False)
            logger.info(f"  当前epoch验证集的run文件已保存在 {validation_run_qrels_path}")
            logger.info(f"  ------------------------------------------------")

            # 每个 epoch 保存一次模型
            if args.checkpointing_steps == "epoch":
                if args.output_dir is not None:

                    output_dir = os.path.join(args.output_dir, experiment_name)
                    os.makedirs(output_dir, exist_ok=True)

                    model_status_save_path = os.path.join(output_dir, f"model_state_epoch_{epoch}.pt")
                    torch.save(model.state_dict(), model_status_save_path)

                    logger.info(f"  模型状态保存在 {model_status_save_path}")
                    logger.info(f"  ------------------------------------------------")
    
    #  存储所有的评测指标为 json 文件
    all_validation_results_path = str(Path(args.measure_result_path) / "validation" / f"base_validation_measure_results_{experiment_name}.json")

    with open(all_validation_results_path, 'w') as f:
        json.dump(all_validation_results, f, indent=4)

    logger.info(f"  验证集的评测结果以存储在: {all_validation_results_path}")
    logger.info(f"  ------------------------------------------------")


if __name__ == "__main__":
    main()
