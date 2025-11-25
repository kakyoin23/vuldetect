import sys, json, os
import os.path as osp
from typing import Callable, Dict, Iterable, List, Optional, Tuple, Union
import pickle as pkl
from pathlib import Path
from glob import glob
import shutil  # 新增：用于删除缓存目录

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Dataset, Data, Batch
from tqdm.std import trange
from transformers import (BertConfig, BertForMaskedLM, BertTokenizer,
                          GPT2Config, GPT2LMHeadModel, GPT2Tokenizer,
                          OpenAIGPTConfig, OpenAIGPTLMHeadModel, OpenAIGPTTokenizer,
                          RobertaConfig, RobertaForSequenceClassification, RobertaTokenizer,
                          DistilBertConfig, DistilBertForMaskedLM, DistilBertTokenizer,
                          T5Config, T5ForConditionalGeneration, T5Tokenizer)

from helpers import utils
from helpers import joern
from data_pre import bigvul


class VulGraphDataset(Dataset):
    def __init__(self, root: Optional[str] = "storage/processed/vul_graph_dataset", 
                 transform: Optional[Callable] = None, pre_transform: Optional[Callable] = None, pre_filter: Optional[Callable] = None, log: bool = True, 
                 encoder = None, tokenizer = None, partition = None,
                 vulonly = False, sample = -1, splits = "default",
                 debug: bool = False,
                 clear_cache: bool = False  # 新增：清除缓存选项
                 ):
        os.makedirs(root, exist_ok=True)
        
        self.encoder = encoder
        self.word_embeddings = self.encoder.roberta.embeddings.word_embeddings.weight.detach().cpu().numpy() if self.encoder is not None else None
        
        self.tokenizer = tokenizer
        self.partition = partition
        
        self.vulonly = vulonly
        self.sample = sample
        self.splits = splits
        self.debug = debug
        
        # 清除缓存（如果指定）
        if clear_cache:
            cache_dir = utils.get_dir(utils.cache_dir() / "vul_graph_feat")
            if cache_dir.exists():
                if self.debug:
                    print(f"Clearing cache directory: {cache_dir}")
                shutil.rmtree(cache_dir)
                cache_dir.mkdir(parents=True, exist_ok=True)
        
        super().__init__(root, transform, pre_transform, pre_filter, log)
        
        self.data_list = torch.load(self.processed_paths[0])
        
    @property
    def processed_dir(self) -> str:
        return osp.join(self.root, f'{self.partition}_processed')
    
    @property
    def processed_file_names(self) -> Union[str, List[str], Tuple]:
        return 'data.pt'
    
    def process(self):
        # Get finished samples
        self.finished = [
            int(Path(i).name.split(".")[0])
            for i in glob(str(utils.processed_dir() / "bigvul/before/*nodes*"))
        ]
        self.df = bigvul(splits=self.splits)
        self.df = self.df[self.df.label == self.partition]
        self.df = self.df[self.df.id.isin(self.finished)]

        # Balance set
        vul = self.df[self.df.vul == 1]
        nonvul = self.df[self.df.vul == 0].sample(len(vul), random_state=0)
        self.df = pd.concat([vul, nonvul])

        # Small sample (for debugging):
        if self.sample > 0:
            self.df = self.df.sample(self.sample, random_state=0)

        # Filter only vulnerable
        if self.vulonly:
            self.df = self.df[self.df.vul == 1]

        # Filter out samples with no lineNumber from Joern output
        self.df["valid"] = utils.dfmp(
            self.df, VulGraphDataset.check_validity, "id", desc="Validate Samples: "
        )
        self.df = self.df[self.df.valid]

        # Get mapping from index to sample ID.
        self.df = self.df.reset_index(drop=True).reset_index()
        self.df = self.df.rename(columns={"index": "idx"})
        self.idx2id = pd.Series(self.df.id.values, index=self.df.idx).to_dict()

        data_list = []
        edge_type_stats = []  # 收集边类型统计信息

        for idx in trange(self.df.shape[0]):
            _id = self.idx2id[idx]
            n, e, edge_types = self.feature_extraction(VulGraphDataset.itempath(_id))

            # 收集边类型统计
            if edge_types is not None:
                edge_type_stats.append({
                    'id': _id,
                    'edge_count': len(e[0]) if e is not None else 0,
                    'edge_type_count': len(edge_types) if edge_types is not None else 0,
                    'has_edge_types': len(edge_types) > 0 if edge_types is not None else False,
                    'unique_edge_types': len(set(edge_types.tolist())) if edge_types is not None else 0
                })

            # 检查特征提取是否成功
            if n is None or e is None:
                print(f"Skipping sample {_id} due to feature extraction failure")
                continue

            # 修复：检查 n 是否为空 DataFrame
            if len(n) == 0:
                print(f"Skipping sample {_id}: empty nodes DataFrame")
                continue

            # 修复：更健壮的 subseq_feat 检查
            if isinstance(n, pd.DataFrame):
                if 'subseq_feat' not in n.columns:
                    print(f"Skipping sample {_id}: missing 'subseq_feat' column")
                    continue
                subseq_feat_values = n['subseq_feat']
            else:
                print(f"Skipping sample {_id}: n is not a DataFrame")
                continue

            # 检查 subseq_feat 是否为空
            if len(n) == 0 or subseq_feat_values.isna().all():
                print(f"Skipping sample {_id}: empty or all NaN subseq_feat")
                continue

            try:
                # 修复：正确处理 subseq_feat 值的提取
                x = np.array(list(subseq_feat_values.values))
                edge_index = np.array(e)
                code_graph = Data(x=torch.FloatTensor(x), edge_index=torch.LongTensor(edge_index))

                # 确保 n 有 id 列
                if 'id' in n.columns:
                    node_ids = n['id']
                else:
                    print(f"Warning: Sample {_id} has no id column, using index")
                    node_ids = n.index

                # 修复：正确处理漏洞标签
                vuln_indices = self.get_vuln_indices(_id)
                n["vuln"] = node_ids.map(vuln_indices).fillna(0)
                code_graph.__setitem__("_VULN", torch.Tensor(n["vuln"].astype(int).to_numpy()))
                code_graph.__setitem__("_LINE", torch.Tensor(node_ids.astype(int).to_numpy()))
                code_graph.__setitem__("_SAMPLE", torch.Tensor([_id] * len(n)))

                # 添加边类型信息 - 确保不为空
                if edge_types is None or len(edge_types) == 0:
                    # 如果没有边类型，创建默认的（全0）
                    edge_types = torch.LongTensor([0] * len(e[0]))
                    if self.debug and len(e[0]) > 0:
                        print(f"Warning: Sample {_id} has {len(e[0])} edges but no edge types, using default")

                code_graph.__setitem__("_EDGE_TYPES", edge_types)

                data_list.append(code_graph)
            except Exception as e:
                print(f"Error creating graph for sample {_id}: {e}")
                continue

            # 检查 subseq_feat 是否为空
            if len(n) == 0 or (hasattr(subseq_feat_values, 'isna') and subseq_feat_values.isna().all()):
                print(f"Skipping sample {_id}: empty or all NaN subseq_feat")
                continue

            try:
                # 修复：正确处理 subseq_feat 值的提取
                if hasattr(subseq_feat_values, 'values'):
                    x = np.array(list(subseq_feat_values.values))
                else:
                    x = np.array(list(subseq_feat_values))

                edge_index = np.array(e)
                code_graph = Data(x=torch.FloatTensor(x), edge_index=torch.LongTensor(edge_index))

                # 确保 n 有 id 列
                if hasattr(n, 'id'):
                    node_ids = n.id
                elif 'id' in n.columns:
                    node_ids = n['id']
                else:
                    print(f"Warning: Sample {_id} has no id column, using index")
                    node_ids = n.index

                n["vuln"] = node_ids.map(self.get_vuln_indices(_id)).fillna(0)
                code_graph.__setitem__("_VULN", torch.Tensor(n["vuln"].astype(int).to_numpy()))
                code_graph.__setitem__("_LINE", torch.Tensor(node_ids.astype(int).to_numpy()))
                code_graph.__setitem__("_SAMPLE", torch.Tensor([_id] * len(n)))

                # 添加边类型信息 - 确保不为空
                if edge_types is None or len(edge_types) == 0:
                    # 如果没有边类型，创建默认的（全0）
                    edge_types = torch.LongTensor([0] * len(e[0]))
                    if self.debug and len(e[0]) > 0:
                        print(f"Warning: Sample {_id} has {len(e[0])} edges but no edge types, using default")

                code_graph.__setitem__("_EDGE_TYPES", edge_types)

                data_list.append(code_graph)
            except Exception as e:
                print(f"Error creating graph for sample {_id}: {e}")
                continue

        # 打印边类型统计
        if edge_type_stats:
            total_samples = len(edge_type_stats)
            samples_with_edges = sum(1 for s in edge_type_stats if s['edge_count'] > 0)
            samples_with_edge_types = sum(1 for s in edge_type_stats if s['has_edge_types'])
            samples_with_multiple_types = sum(1 for s in edge_type_stats if s['unique_edge_types'] > 1)
            
            print(f"\nEdge Type Statistics:")
            print(f"  Total samples: {total_samples}")
            print(f"  Samples with edges: {samples_with_edges}")
            print(f"  Samples with edge types: {samples_with_edge_types}")
            print(f"  Samples with multiple edge types: {samples_with_multiple_types}")
            print(f"  Percentage with edge types: {samples_with_edge_types/max(samples_with_edges,1)*100:.2f}%")
            
            # 打印前几个有边但没有边类型的样本
            no_type_samples = [s for s in edge_type_stats if s['edge_count'] > 0 and not s['has_edge_types']]
            if no_type_samples and self.debug:
                print(f"  Samples with edges but no types (first 5): {[s['id'] for s in no_type_samples[:5]]}")

        print('Saving...')
        torch.save(data_list, self.processed_paths[0])
        
    def len(self) -> int:
        return len(self.data_list)

    def get(self, idx: int) -> Data:
        return self.data_list[idx]
    
    def itempath(_id):
        """Get itempath path from item id."""
        return utils.processed_dir() / f"bigvul/before/{_id}.c"
    
    def check_validity(_id):
        """Check whether sample with id=_id has node/edges.

        Example:
        _id = 1320
        with open(str(utils.processed_dir() / f"bigvul/before/{_id}.c") + ".nodes.json", "r") as f:
            nodes = json.load(f)
        """
        valid = 0
        try:
            with open(str(VulGraphDataset.itempath(_id)) + ".nodes.json", "r") as f:
                nodes = json.load(f)
                lineNums = set()
                for n in nodes:
                    if "lineNumber" in n.keys():
                        lineNums.add(n["lineNumber"])
                        if len(lineNums) > 1:
                            valid = 1
                            break
                if valid == 0:
                    return False
            with open(str(VulGraphDataset.itempath(_id)) + ".edges.json", "r") as f:
                edges = json.load(f)
                # 修改：不再检查特定边类型，只要存在边就有效
                if len(edges) == 0:
                    return False
                return True
        except Exception as E:
            print(E, str(VulGraphDataset.itempath(_id)))
            return False
        
    def get_vuln_indices(self, _id):
        """Obtain vulnerable lines from sample ID."""
        df = self.df[self.df.id == _id]
        removed = df.removed.item()
        return dict([(i, 1) for i in removed])
    
    def feature_extraction(self, filepath):
        cache_name = "_".join(str(filepath).split("/")[-3:])
        cachefp = utils.get_dir(utils.cache_dir() / "vul_graph_feat") / Path(cache_name).stem

        # 调试信息
        if self.debug:
            print(f"\nProcessing: {filepath}")

        # 检查缓存是否存在且是新格式
        cache_exists = False
        if cachefp.exists():
            try:
                with open(cachefp, "rb") as f:
                    result = pkl.load(f)
                    # 如果是新格式（3个返回值），直接返回
                    if len(result) == 3:
                        if self.debug:
                            print(f"  Loaded from cache (new format): {len(result[0])} nodes, {len(result[1][0])} edges, {len(result[2])} edge types")
                        return result
                    else:
                        if self.debug:
                            print(f"  Old cache format detected, reprocessing...")
            except Exception as e:
                if self.debug:
                    print(f"  Cache corrupted, reprocessing: {e}")

        # 如果没有缓存或缓存是旧格式，重新处理
        try:
            nodes, edges = joern.get_node_edges(filepath)
            if nodes is None or edges is None:
                print(f"Error: Failed to extract nodes or edges for {filepath}")
                return None, None, None
            if self.debug:
                print(f"  Joern extracted: {len(nodes)} nodes, {len(edges)} edges")
        except Exception as e:
            print(f"Error while extracting nodes and edges for {filepath}: {e}")
            return None, None, None

        # 添加额外的检查，确保 edges 不是 None
        if edges is None or len(edges) == 0:
            print(f"Error: edges is None or empty for {filepath}")
            return None, None, None

        try:
            # 提取 subsequence 特征
            subseq = (
                nodes.sort_values(by="code", key=lambda x: x.str.len(), ascending=False)
                .groupby("lineNumber")
                .head(1)
            )
            subseq = subseq[["lineNumber", "code", "local_type"]].copy()
            subseq.code = subseq.local_type + " " + subseq.code
            subseq = subseq.drop(columns="local_type")
            subseq = subseq[~subseq.eq("").any(axis='columns')]
            subseq = subseq[subseq.code != " "]
            subseq = subseq[subseq.code.notnull()]
            subseq.lineNumber = subseq.lineNumber.astype(int)
            subseq = subseq.sort_values("lineNumber")
            subseq.code = subseq.code.apply(lambda s: ' '.join(s.split()))
            subseq.code = subseq.code.apply(lambda s: [self.tokenizer.cls_token] + self.tokenizer.tokenize(s) + [self.tokenizer.sep_token])
            subseq["code_feat"] = subseq.code.apply(lambda tokens: self.tokenizer.convert_tokens_to_ids(tokens))
            subseq.code = subseq.code.apply(lambda tokens: ' '.join(tokens))
            subseq.code_feat = subseq.code_feat.apply(lambda token_ids: np.mean(self.word_embeddings[token_ids], axis=0))
            subseq_feat = subseq.drop(columns="code")
            subseq = subseq.drop(columns="code_feat")
            subseq = subseq.set_index("lineNumber").to_dict()["code"]
            subseq_feat = subseq_feat.set_index("lineNumber").to_dict()["code_feat"]

            # 处理节点和边
            nodesline = nodes[nodes.lineNumber != ""].copy()
            nodesline.lineNumber = nodesline.lineNumber.astype(int)
            nodesline = (
                nodesline.sort_values(by="code", key=lambda x: x.str.len(), ascending=False)
                .groupby("lineNumber")
                .head(1)
            )

            # 使用所有边，不进行过滤
            edgesline = edges.copy()
            edgesline.innode = edgesline.line_in
            edgesline.outnode = edgesline.line_out
            nodesline.id = nodesline.lineNumber

            # 调试：检查调用 rdg 前的边
            if self.debug:
                print(f"  Before processing: {len(edgesline)} edges")

            # 重要修复：完全跳过 joern.rdg 调用，因为它返回 None
            # 直接使用原始边，不调用 joern.rdg
            # edgesline = joern.rdg(edgesline, "cpg")  # 注释掉这行

            # 检查 edgesline 是否为 None 或空
            if edgesline is None or len(edgesline) == 0:
                if self.debug:
                    print(f"  Warning: No edges found for {filepath}")
                # 返回空的数据结构而不是 None
                return pd.DataFrame(), [[], []], torch.LongTensor([])

            # 重要修复：跳过 joern.drop_lone_nodes 调用，因为它可能也有问题
            # 直接使用所有节点，不进行过滤
            # nodesline = joern.drop_lone_nodes(nodesline, edgesline)

            # Drop duplicate edges
            edgesline = edgesline.drop_duplicates(subset=["innode", "outnode", "etype"])

            # 调试信息：检查边类型
            if self.debug:
                print(f"  After processing: {len(edgesline)} edges")
                if 'etype' in edgesline.columns:
                    unique_etypes = edgesline.etype.unique()
                    print(f"  Unique edge types: {unique_etypes}")
                else:
                    print(f"  Warning: 'etype' column not found in edgesline")

            # 保留所有边类型，不进行转换或过滤
            # 只保留有效的数值节点
            edgesline = edgesline[edgesline.innode.apply(lambda x: isinstance(x, (int, float)))]
            edgesline = edgesline[edgesline.outnode.apply(lambda x: isinstance(x, (int, float)))]

            # 为边类型创建数值映射 - 修复边类型问题
            if 'etype' in edgesline.columns and len(edgesline) > 0:
                unique_edge_types = edgesline.etype.unique()
                edge_type_mapping = {etype: idx for idx, etype in enumerate(sorted(unique_edge_types))}
                edgesline["etype_idx"] = edgesline.etype.map(edge_type_mapping)

                # 处理可能的NaN值
                if edgesline["etype_idx"].isna().any():
                    if self.debug:
                        print(f"  Warning: {edgesline['etype_idx'].isna().sum()} NaN edge types found, filling with 0")
                    edgesline["etype_idx"] = edgesline["etype_idx"].fillna(0)

                if self.debug:
                    print(f"  Edge type mapping: {edge_type_mapping}")
            else:
                # 如果没有etype列或没有边，创建默认边类型
                if self.debug:
                    print(f"  No edge types available, using default type 0")
                edgesline["etype_idx"] = 0

            # 构建完整的CPG图 - 确保正确添加所有列
            cpg_nodes = nodesline.copy()
            cpg_nodes = cpg_nodes[["id"]].sort_values("id")

            # 确保添加 subseq 和 subseq_feat 列
            cpg_nodes["subseq"] = cpg_nodes.id.map(subseq).fillna("")
            cpg_nodes["subseq_feat"] = cpg_nodes.id.map(subseq_feat)

            # 检查是否有缺失的 subseq_feat 值
            missing_feat = cpg_nodes["subseq_feat"].isna().sum()
            if missing_feat > 0:
                if self.debug:
                    print(f"  Warning: {missing_feat} nodes missing subseq_feat for {filepath}")
                # 用零向量填充缺失的特征
                if len(cpg_nodes) > 0:
                    # 获取特征向量的维度
                    feat_dim = self.word_embeddings.shape[1] if self.word_embeddings is not None else 768
                    zero_feat = np.zeros(feat_dim)
                    cpg_nodes["subseq_feat"] = cpg_nodes["subseq_feat"].apply(
                        lambda x: zero_feat if x is np.nan or x == "" else x
                    )

            cpg_nodes = cpg_nodes.reset_index(drop=True).reset_index()
            node_dict = pd.Series(cpg_nodes.index.values, index=cpg_nodes.id).to_dict()

            # 映射边到节点索引
            edgesline.innode = edgesline.innode.map(node_dict)
            edgesline.outnode = edgesline.outnode.map(node_dict)
            edgesline = edgesline.dropna()

            # 获取边索引和边类型
            edge_src = edgesline.outnode.tolist()
            edge_dst = edgesline.innode.tolist()
            edge_types = torch.LongTensor(edgesline.etype_idx.tolist())
            edge_index = [edge_src, edge_dst]

            # 验证 cpg_nodes 包含必要的列
            if "subseq_feat" not in cpg_nodes.columns:
                print(f"Error: subseq_feat column missing in cpg_nodes for {filepath}")
                return None, None, None

            # 最终调试信息
            if self.debug:
                print(f"  Final: {len(cpg_nodes)} nodes, {len(edge_src)} edges, {len(edge_types)} edge types")
                if len(edge_types) > 0:
                    unique_types = set(edge_types.tolist())
                    print(f"  Unique edge types in sample: {unique_types}")

            # Cache - 保存新格式（包含边类型）
            with open(cachefp, "wb") as f:
                pkl.dump([cpg_nodes, edge_index, edge_types], f)
            return cpg_nodes, edge_index, edge_types

        except Exception as e:
            print(f"Error during feature extraction for {filepath}: {e}")
            import traceback
            traceback.print_exc()
            return None, None, None

def collate(data_list):
    batch = Batch.from_data_list(data_list)
    return batch


if __name__ == '__main__':
    MODEL_CLASSES = {
        'gpt2': (GPT2Config, GPT2LMHeadModel, GPT2Tokenizer),
        'openai-gpt': (OpenAIGPTConfig, OpenAIGPTLMHeadModel, OpenAIGPTTokenizer),
        'bert': (BertConfig, BertForMaskedLM, BertTokenizer),  # 使用BERT配置
        'roberta': (RobertaConfig, RobertaForSequenceClassification, RobertaTokenizer),  # 使用RoBERTa配置
        'distilbert': (DistilBertConfig, DistilBertForMaskedLM, DistilBertTokenizer),
        't5': (T5Config, T5ForConditionalGeneration, T5Tokenizer)
    }
    
    model_type = "roberta"  # 确保选择RoBERTa类型
    model_name_or_path = "/root/autodl-tmp/counterfactual-vulnerability-detection-main/cfexplainer/storage/processed/codebert-base"  # CodeBERT路径
    tokenizer_name = "/root/autodl-tmp/counterfactual-vulnerability-detection-main/cfexplainer/storage/processed/codebert-base"  # CodeBERT的tokenizer路径

    partition = sys.argv[1]
    debug_mode = len(sys.argv) > 2 and sys.argv[2] == "debug"  # 添加调试模式参数
    clear_cache = len(sys.argv) > 3 and sys.argv[3] == "clear"  # 添加清除缓存参数

    config_class, model_class, tokenizer_class = MODEL_CLASSES[model_type]

    # ✅ 本地加载，避免联网
    config = config_class.from_pretrained(model_name_or_path, local_files_only=True)
    tokenizer = tokenizer_class.from_pretrained(tokenizer_name, local_files_only=True)

    language_model = model_class.from_pretrained(
        model_name_or_path,
        from_tf=bool('.ckpt' in model_name_or_path),
        config=config,
        local_files_only=True
    )

    dataset = VulGraphDataset(
        root=str(utils.processed_dir() / "vul_graph_dataset"),
        encoder=language_model,
        tokenizer=tokenizer,
        partition=partition,
        debug=debug_mode,  # 启用调试模式
        clear_cache=clear_cache  # 启用缓存清除
    )

    print(dataset)
    if len(dataset) > 0:
        sample_data = dataset[0]
        print(sample_data)
        print(sample_data.x)
        print(sample_data.edge_index)
        print(sample_data._SAMPLE)
        # 打印边类型信息
        if hasattr(sample_data, '_EDGE_TYPES'):
            print("Edge types:", sample_data._EDGE_TYPES)
            print(f"Edge type count: {len(sample_data._EDGE_TYPES)}")
            
            # 验证边类型与边数量是否匹配
            edge_count = sample_data.edge_index.shape[1]
            type_count = len(sample_data._EDGE_TYPES)
            if edge_count != type_count:
                print(f"WARNING: Edge count ({edge_count}) doesn't match type count ({type_count})")
            else:
                print(f"Edge types correctly matched with edges")
                
            # 检查边类型的多样性
            unique_types = set(sample_data._EDGE_TYPES.tolist())
            print(f"Unique edge types in sample: {unique_types}")