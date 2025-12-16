import torch
import torch.nn as nn
from transformers import BertModel
from typing import Dict, List, Tuple, Any, Optional, NamedTuple
from torch_geometric.nn import GCNConv
from torch_geometric.nn import global_mean_pool
from torch_geometric.data import Data, Batch
from criteria import PairInBatchNegCoSentLoss, PairwiseHingeLoss


class OutputTuple(NamedTuple):
    loss: Optional[torch.Tensor] = None
    scores: Optional[torch.Tensor] = None
    # query_vector: Optional[torch.Tensor] = None
    # doc_vector: Optional[torch.Tensor] = None
    # embedding: Optional[torch.Tensor] = None

class MyModel(nn.Module):
    def __init__(
            self,
            model_name_or_path: str,
            adj_item_num: int,
            ei_align: bool,
            ei_aggre: bool,
            qk_fusion: bool,
            cl_weight: float,
    ):
        super().__init__()
        self.ei_align = ei_align
        self.ei_aggre = ei_aggre
        self.qk_fusion = qk_fusion
        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        self.encoder = BertModel.from_pretrained(model_name_or_path)
        self.hidden_size = self.encoder.config.hidden_size
        self.adj_item_num = adj_item_num

        if self.ei_aggre:
            self.gcn1 = GCNConv(self.hidden_size, 128)
            self.gcn2 = GCNConv(128, self.hidden_size)

        if self.qk_fusion:
            # self.query_knowledge_fusion = nn.Linear(self.hidden_size * 2, self.hidden_size)
            self.query_knowledge_fusion = nn.Sequential(
                nn.Linear(self.hidden_size * 2, self.hidden_size),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(self.hidden_size, self.hidden_size)
            )

        if self.ei_aggre:
            self.classifier = nn.Linear(self.hidden_size * 2, 1)
        else:
            self.classifier = nn.Linear(self.hidden_size, 1)

        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.softmax = nn.Softmax(dim=1)
        self.dropout = nn.Dropout(0.1)

        self.lambda1 = cl_weight  # 权重系数
        self.lambda2 = 1 - self.lambda1

        if self.training:
            self.loss_function1 = PairInBatchNegCoSentLoss()
            self.loss_function2 = PairwiseHingeLoss()

    def create_subgraph_data(self, V_qd, V_s, V_t, include_V_qd_node: bool=True):
        '''
        构建一个子图
        V_qd: shape [1, 768]
        V_s: shape [4, 768]
        V_t: shape [4, 768]
        '''
        if include_V_qd_node:
            # 创建节点特征张量
            x = torch.cat([V_qd, V_s, V_t], dim=0)    # shape [9, 768]

            # 边的定义
            # Create edge indices
            num_s = V_s.size(0)
            num_t = V_t.size(0)
            # V_qd 的索引是 0
            # V_s 的索引是 1 到 num_s
            # V_t 的索引是 num_s + 1 到 num_s + num_t

            # 连接所有的源语言实体和目标语言实体
            edge_index = [[i, i + num_s] for i in range(1, num_s + 1)]
            # 将 V_qd 和其对应的源语言和目标语言实体连接
            edge_index.extend([[0, 1], [0, num_s + 1]])

            # 连接查询对应的源语言实体的相邻源语言实体
            for i in range(1, num_s):
                edge_index.append([1, i + 1])        
            # 连接查询对应的目标语言实体的相邻目标语言实体
            for i in range(1, num_t):
                edge_index.append([num_s + 1, i + num_s + 1])
        else:
            # 创建节点特征张量
            x = torch.cat([V_s, V_t], dim=0)    # shape [8, 768]

            # 边的定义
            # Create edge indices
            num_s = V_s.size(0)
            num_t = V_t.size(0)
            # V_s 的索引是 0 到 num_s - 1
            # V_t 的索引是 num_s 到 num_s + num_t - 1

            # 连接所有的源语言实体和目标语言实体
            edge_index = [[i, i + num_s] for i in range(num_s)]

            # 连接查询对应的源语言实体的相邻源语言实体
            for i in range(1, num_s):
                edge_index.append([0, i])        
            # 连接查询对应的目标语言实体的相邻目标语言实体
            for i in range(1, num_t):
                edge_index.append([num_s, num_s + i])

        # Make edges bidirectional
        edge_index = edge_index + [[j, i] for i, j in edge_index]   

        # 将 edge_index 转换为张量
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        # 创建图数据对象
        data = Data(x=x, edge_index=edge_index)

        return data

    
    def construct_graph_batch_data(self, V_qd_batch, V_s_batch, V_t_batch):
        '''
        构建图的批处理数据 加速计算
        '''
        data_list = []

        for i in range(V_s_batch.size(0)):
            data = self.create_subgraph_data(V_qd_batch[i], V_s_batch[i], V_t_batch[i])
            data_list.append(data)

        batch_data = Batch.from_data_list(data_list)

        return batch_data

    def forward(self, qd_batch, ed_s_batch, ed_t_batch):

        query_doc_output = self.encoder(**qd_batch)
        entity_desc_s_output = self.encoder(**ed_s_batch)
        entity_desc_t_output = self.encoder(**ed_t_batch)

        # [2 * batch_size, self.hidden_size] -> [16, 768]
        V_qd = query_doc_output.last_hidden_state[:, 0, :]
        # [(1 + self.adj_item_num) * batch_size, self.hidden_size] -> [32, 768]
        V_entity_desc_s = entity_desc_s_output.last_hidden_state[:, 0, :]
        # [(1 + self.adj_item_num) * batch_size, self.hidden_size] -> [32, 768]
        V_entity_desc_t = entity_desc_t_output.last_hidden_state[:, 0, :]

        if self.ei_aggre:
            # 变换 query_doc_embedding entity_desc_s_embedding entity_desc_t_embedding 的维度 构建图结构
            # [16, 1, 768]
            V_qd_dim_trans = V_qd.unsqueeze(1)

            if self.training:
                # [16, 4, 768] 重构一下 实体向量的维度 并将每一组（实体+相邻实体）重复一份
                V_entity_desc_s_dim_trans = V_entity_desc_s.view(-1, (1 + self.adj_item_num), self.hidden_size).repeat_interleave(2, dim=0)
                # [16, 4, 768]
                V_entity_desc_t_dim_trans = V_entity_desc_t.view(-1, (1 + self.adj_item_num), self.hidden_size).repeat_interleave(2, dim=0)
            else:
                # [8, 4, 768]
                V_entity_desc_s_dim_trans = V_entity_desc_s.view(-1, (1 + self.adj_item_num), self.hidden_size)
                # [8, 4, 768]
                V_entity_desc_t_dim_trans = V_entity_desc_t.view(-1, (1 + self.adj_item_num), self.hidden_size)

            # 获取 图结构 数据
            # graph_batch_data: DataBatch(x=[128, 768], edge_index=[2, 224], batch=[128], ptr=[17])
            graph_batch_data = self.construct_graph_batch_data(V_qd_dim_trans, V_entity_desc_s_dim_trans, V_entity_desc_t_dim_trans)
            graph_batch_data.to(self.device)
            # 获取 图节点向量 和 图的边数据
            x, edge_index = graph_batch_data.x, graph_batch_data.edge_index

            x = self.relu(self.gcn1(x, edge_index))
            x = self.gcn2(x, edge_index)

            # 使用全局平均池化获取整个图的向量表示
            V_kg = global_mean_pool(x, graph_batch_data.batch)  # shape: [16, 768]

        if self.qk_fusion:
            # V_q_kg -> [16, 768]
            V_q_kg = self.query_knowledge_fusion(torch.cat((V_qd, V_kg), dim=-1))
            V_q_kg = self.tanh(V_q_kg)
            V_q_kg = self.dropout(V_q_kg)

            # 得分
            scores = self.sigmoid(self.classifier(torch.cat((V_qd, V_q_kg), dim=-1)))
        elif self.ei_aggre:
            scores = self.sigmoid(self.classifier(torch.cat((V_qd, V_kg), dim=-1)))
        else:
            scores = self.sigmoid(self.classifier(V_qd))

        if self.training:
            # scores -> [8, 2]
            scores = scores.view(-1, 2)
            # scores -> [8, 2]
            scores = self.softmax(scores)
            target = torch.tensor([1, 0], device=scores.device, dtype=torch.long).repeat(scores.size()[0], 1)
            loss2 = self.loss_function2(scores, target)
            
            if self.ei_align:
                loss1 = self.loss_function1(V_entity_desc_s, V_entity_desc_t)
                loss = self.lambda1 * loss1 + self.lambda2 * loss2
            else:
                loss = loss2
        else:
            loss = None

        return OutputTuple(
            loss=loss,
            scores=scores
        )

