import torch
import torch.nn.functional as F
from torch_geometric.datasets import ZINC
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GENConv, global_add_pool
from preprocess import _process, Logger, Trainer
import os
import sys
import argparse
import time
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csgnn.experiment_args import add_chordless_flags, apply_ablation
from csgnn.experiment_io import append_csv, peak_gpu_mem_mb

TIMING_FIELDS = [
    "dataset",
    "stage",
    "seconds",
    "k",
    "ablation",
    "num_graphs",
    "num_cp",
    "num_cc",
    "peak_gpu_mem_mb",
]


def _support_totals(dataset):
    num_cp, num_cc, preprocess_time = 0, 0, 0.0
    for data in dataset:
        num_cp += int(getattr(data, "num_cp", 0))
        num_cc += int(getattr(data, "num_cc", 0))
        preprocess_time += float(getattr(data, "preprocess_time", 0.0))
    return num_cp, num_cc, preprocess_time


def _record_stage(path, stage, seconds, num_graphs, num_cp=0, num_cc=0):
    append_csv(path, TIMING_FIELDS, {
        "dataset": "ZINC",
        "stage": stage,
        "seconds": seconds,
        "k": args.k,
        "ablation": args.ablation,
        "num_graphs": num_graphs,
        "num_cp": num_cp,
        "num_cc": num_cc,
        "peak_gpu_mem_mb": peak_gpu_mem_mb(),
    })

# 定义一个简单的GEN模型
torch.manual_seed(2025)
class GEN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=5, lstm_hidden_size=64, lstm_num_layers=1, use_lstm=True):
        super(GEN, self).__init__()
        self.fc = torch.nn.Linear(in_channels + 8, hidden_channels)
        self.edge_emb = torch.nn.Embedding(4, hidden_channels)
        self.convs = torch.nn.ModuleList([GENConv(hidden_channels, hidden_channels) for _ in range(num_layers)])
        self.bns = torch.nn.ModuleList([torch.nn.BatchNorm1d(hidden_channels) for _ in range(num_layers)])
        self.use_lstm = use_lstm
        if self.use_lstm:
            self.lstm = torch.nn.LSTM(hidden_channels, lstm_hidden_size, lstm_num_layers, batch_first=True)
            self.lin = torch.nn.Linear(lstm_hidden_size, out_channels)
        else:
            self.lin = torch.nn.Linear(hidden_channels, out_channels)
        self.num_layers = num_layers
        


    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        edge_attr =self.edge_emb(data.edge_attr)
        x = torch.cat((x, data.node_cycle_counts), dim=1)
        x = x.float()
        x = self.fc(x)

        for i in range(self.num_layers):
            x = self.convs[i](x, edge_index,edge_attr=edge_attr)
            x = self.bns[i](x)
            x = F.relu(x)

        x = global_add_pool(x, batch)
        if self.use_lstm:
            x = x.unsqueeze(1)  # 添加时间步维度
            x, (h_n, c_n) = self.lstm(x)
            x = x.squeeze(1)  # 移除时间步维度
        x = self.lin(x)
        return x

parser = argparse.ArgumentParser()
parser.add_argument("--k", type=int, default=9)
parser.add_argument("--lr", type=float, default=0.001)
parser.add_argument("--epochs", type=int, default=1000)
add_chordless_flags(parser)
args = parser.parse_args()
apply_ablation(args)

# 加载 ZINC 数据集
load_start = time.perf_counter()
dataset = ZINC(root='data/ZINC', subset=False)
train_dataset = ZINC(root='data/ZINC', split='train', subset=False)  # 训练集
test_dataset = ZINC(root='data/ZINC', split='test', subset=False)  # 测试集
raw_load_time_sec = time.perf_counter() - load_start

preprocess_start = time.perf_counter()
train_dataset, test_dataset = _process(train_dataset, k=args.k), _process(test_dataset, k=args.k)
preprocess_wall_time_sec = time.perf_counter() - preprocess_start
train_num_cp, train_num_cc, train_preprocess_sum = _support_totals(train_dataset)
test_num_cp, test_num_cc, test_preprocess_sum = _support_totals(test_dataset)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = GEN(in_channels=dataset.num_features, hidden_channels=128, out_channels=1, use_lstm=args.ablation != "no_lstm").to(device)
lr = args.lr
trainer = Trainer(model, train_loader, test_loader, device, lr=lr)

if not os.path.exists("log"):
    os.makedirs("log")
# 打开 log 文件
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
log_file_path = f"log/GEN+cycle_k{args.k}_{args.ablation}_lr_{lr}_{timestamp}.txt"
timing_file_path = Path("results") / "timing" / f"ZINC_k{args.k}_{args.ablation}_{timestamp}.csv"
log_file = open(log_file_path, "w")
sys.stdout = Logger(sys.stdout, log_file)
_record_stage(timing_file_path, "raw_dataset_load", raw_load_time_sec, len(dataset))
_record_stage(
    timing_file_path,
    "chordless_preprocess_wall",
    preprocess_wall_time_sec,
    len(train_dataset) + len(test_dataset),
    train_num_cp + test_num_cp,
    train_num_cc + test_num_cc,
)
_record_stage(
    timing_file_path,
    "chordless_preprocess_sum",
    train_preprocess_sum + test_preprocess_sum,
    len(train_dataset) + len(test_dataset),
    train_num_cp + test_num_cp,
    train_num_cc + test_num_cc,
)
best_loss = 1
# 训练和测试模型
train_total_time_sec = 0.0
test_total_time_sec = 0.0
loop_start = time.perf_counter()
for epoch in range(1, args.epochs + 1):
    epoch_train_start = time.perf_counter()
    train_loss = trainer.train()
    epoch_train_time = time.perf_counter() - epoch_train_start
    train_total_time_sec += epoch_train_time
    epoch_test_start = time.perf_counter()
    test_loss = trainer.test()
    epoch_test_time = time.perf_counter() - epoch_test_start
    test_total_time_sec += epoch_test_time
    best_loss = min(test_loss, best_loss)
    print(f'Epoch: {epoch:03d}, Train Loss: {train_loss:.4f}, Test MAE: {test_loss:.4f}, Best MAE: {best_loss:.4f}, Train Time: {epoch_train_time:.3f}s, Test Time: {epoch_test_time:.3f}s')

_record_stage(timing_file_path, "train_total", train_total_time_sec, len(train_dataset), train_num_cp, train_num_cc)
_record_stage(timing_file_path, "test_total", test_total_time_sec, len(test_dataset), test_num_cp, test_num_cc)
_record_stage(timing_file_path, "train_test_loop_total", time.perf_counter() - loop_start, len(train_dataset) + len(test_dataset), train_num_cp + test_num_cp, train_num_cc + test_num_cc)
