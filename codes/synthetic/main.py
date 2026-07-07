try:
    from dataset import CSL
except ImportError:
    CSL = None

from dataset import (
    EXP,
    SR25
)

from networks.model import CSGNN
from utils.loader import prepare_loaders
from utils.logger import PrinterLogger
from utils.stopper import Patience

import numpy as np
import datetime
import logging
import argparse
import os, json, pickle, time, csv
import torch
from torch import nn
import tqdm
from collections import defaultdict
from torch_geometric.loader import DataLoader

DATASETS = {
    "EXP": EXP.EXP,
    "CEXP": EXP.EXP,
    "SR25": SR25.SR25,
}
if CSL is not None:
    DATASETS["CSL"] = CSL.CSL
SR25_NAMES = [
    'graph8c.g6',
    'sr16622.g6',
    'sr251256.g6',
    'sr261034.g6',
    'sr281264.g6',
    'sr291467.g6',
    'sr361446.g6',
    'sr401224.g6'
]
DATASET_NAMES = {
    'SR25': SR25_NAMES,
    'EXP': ['EXP']
}
if CSL is not None:
    DATASET_NAMES['CSL'] = ['CSL']

TIMING_FIELDS = [
    "dataset",
    "graph_id",
    "task",
    "stage",
    "seconds",
    "num_graphs",
    "num_cp",
    "num_cc",
    "peak_gpu_mem_mb",
]


def _peak_gpu_mem_mb():
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024 ** 2)


def _write_timing_rows(rows):
    if not rows:
        return
    timing_path = os.path.join(args.results_dir, args.dataset, f"timing{now}.csv")
    os.makedirs(os.path.dirname(timing_path), exist_ok=True)
    file_exists = os.path.exists(timing_path)
    with open(timing_path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TIMING_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


def _dataset_support_counts(dataset):
    num_cp, num_cc, preprocess_time = 0, 0, 0.0
    source = getattr(dataset, "dataset", dataset)
    datalist = getattr(source, "datalist", None)
    if datalist is None:
        return num_cp, num_cc, preprocess_time
    for data in datalist:
        num_cp += int(getattr(data, "num_cp", 0))
        num_cc += int(getattr(data, "num_cc", 0))
        preprocess_time += float(getattr(data, "preprocess_time", 0.0))
    return num_cp, num_cc, preprocess_time


def train(model, data, criterion, optimizer):
    output = model(data)
    loss_train = criterion(output, data.y)
    optimizer.zero_grad()
    loss_train.backward()
    optimizer.step()
    return output, loss_train


@torch.no_grad()
def test(model, data, criterion):
    output = model(data)
    loss_test = criterion(output, data.y)
    return output, loss_test


def train_class(model, loaders, epochs=200, patience=100, lr=1e-2, r=None, print_errors=False):
    train_start = time.perf_counter()
    train_loader, val_loader, test_loader = loaders
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    checkpoint_path = os.path.join(args.model_dir, args.dataset, "model" + now + ".pth.tar")
    early_stopper = Patience(patience=patience, use_loss=False,
                             save_path=checkpoint_path)

    criterion = nn.CrossEntropyLoss()
    early_stopper.val_acc = 0
    pbar_train = tqdm.tqdm(range(epochs), desc="Epoch 0 Loss 0")
    for epoch in pbar_train:
        model.train()
        train_loss = 0
        train_correct = 0
        for idx, data in enumerate(train_loader):
            data = data.to(device)
            output, loss = train(model, data, criterion, optimizer)
            train_loss += loss.item() * data.num_graphs
            preds = output.max(1)[1].type_as(data.y)
            train_correct += torch.sum(preds.eq(data.y.double())).item()

        val_loss = 0
        val_correct = 0
        all_preds, ys = [], []
        model.eval()
        for idx, data in enumerate(val_loader):
            output, loss = test(model, data.to(device), criterion)
            val_loss += loss.item() * data.num_graphs
            preds = output.max(1)[1].type_as(data.y)
            val_correct += torch.sum(preds.eq(data.y.double())).item()
            all_preds.append(preds)
            ys.append(data.y)

        val_acc = val_correct / len(val_loader.dataset)
        val_loss = val_loss / len(val_loader.dataset)
        train_loss = train_loss / len(train_loader.dataset)
        train_acc = train_correct / len(train_loader.dataset)

        if all([val_acc > early_stopper.val_acc, print_errors]):
            print(torch.cat([
                torch.cat(all_preds).unsqueeze(1),
                torch.cat(ys).unsqueeze(1),

            ], dim=1))

        if early_stopper.stop(epoch, val_loss, val_acc, model=model):
            break

        pbar_train.set_description(
            f"Epoch {epoch + 1} Train Loss {train_loss:0.3f} Train Acc {train_acc:0.3f} Val loss {round(val_loss, 3)} Val acc {round(val_acc, 3)} Best Val Loss {round(early_stopper.val_loss, 3)} Best Val Acc {early_stopper.val_acc:0.3f}")

    checkpoint = torch.load(checkpoint_path)
    epoch = checkpoint['epoch']
    model.load_state_dict(checkpoint['state_dict'])

    test_count, test_correct = 0, 0
    val_count, val_correct = 0, 0
    train_count, train_correct = 0, 0

    model.eval()

    for idx, data in enumerate(train_loader):
        output, loss = test(model, data.to(device), criterion)
        train_count += output.size(0)
        preds = output.max(1)[1].type_as(data.y)
        train_correct += torch.sum(preds.eq(data.y.double())).item()

    for idx, data in enumerate(val_loader):
        output, loss = test(model, data.to(device), criterion)
        val_count += output.size(0)
        preds = output.max(1)[1].type_as(data.y)
        val_correct += torch.sum(preds.eq(data.y.double())).item()

    for idx, data in enumerate(test_loader):
        output, loss = test(model, data.to(device), criterion)
        test_count += output.size(0)
        preds = output.max(1)[1].type_as(data.y)
        test_correct += torch.sum(preds.eq(data.y.double())).item()

    log.print_and_log(
        f"Train Acc {(train_correct / train_count):0.2f} Val Acc {(val_correct / val_count):0.2f} Test Acc {(test_correct / test_count):0.2f}")

    train_time_sec = time.perf_counter() - train_start
    return train_correct / train_count, val_correct / val_count, test_correct / test_count, train_time_sec


def main_class(dataset, model_config, train_config):
    splits = dataset.get_all_splits_idx()
    results = defaultdict(list)
    n_splits = dataset.n_splits
    model = CSGNN(device=device, **model_config).to(device)

    for index in range(n_splits):
        model.reset_parameters()
        log.print_and_log(f'Split {index + 1}/{n_splits}')

        train_loader, val_loader, test_loader = prepare_loaders(
            dataset,
            splits,
            batch_size=train_config["batch_size"],
            index=index)

        train_acc, val_acc, test_acc, train_time_sec = train_class(
            model,
            (train_loader, val_loader, test_loader),
            epochs=train_config["epochs"],
            patience=train_config["patience"],
            lr=train_config["lr"])

        results["train"].append(train_acc)
        results["val"].append(val_acc)
        results["test"].append(test_acc)
        results["train_time_sec"].append(train_time_sec)

    return {k: np.asarray(v) for k, v in results.items()}


def _isomorphism(preds, eps=1e-5, p=2):
    # NB: here we return the failure percentage... the smaller the better!
    assert preds is not None
    # assert preds.dtype == np.float64
    preds = torch.tensor(preds, dtype=torch.float64)
    #print(preds)
    mm = torch.pdist(preds, p=p)
    wrong = (mm < eps).sum().item()
    metric = wrong / mm.shape[0]
    return metric


def main_iso(dataset, model_config, train_config):
    iso_start = time.perf_counter()
    loader = DataLoader(dataset,
                        batch_size=train_config["batch_size"],
                        shuffle=False)
    model = CSGNN(predict=False, device=device, **model_config).to(device)
    res = []
    seeds = train_config.get("seeds", list(range(5)))
    for seed in seeds:
        torch.manual_seed(seed)
        model.reset_parameters()
        embeddings, lst = [], []
        model.eval()
        for data in tqdm.tqdm(loader):
            pre = model(data.to(device))
            embeddings.append(pre.detach().cpu())
        print(f'Failure Rate : {_isomorphism(torch.cat(embeddings, 0).detach().cpu().numpy())}')
        res.append(_isomorphism(torch.cat(embeddings, 0).detach().cpu().numpy()))

    return {'n_sim_pairs': np.asarray(res), 'eval_time_sec': np.asarray([time.perf_counter() - iso_start])}


MAIN_FUNC = {"iso": main_iso, "classification": main_class}

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='GNN baselines on ogbgmol* data with Pytorch Geometrics')
    parser.add_argument('--device', type=str, default="cuda",
                        help='choose between cuda or cpu')
    parser.add_argument('--dataset', type=str, default="EXP",
                        help='Experimental dataset name (default: EXP)')
    parser.add_argument('--dataset_name', type=str, default=None,
                        help='Optional single graph/data file within a dataset, e.g. graph8c.g6 for SR25')
    parser.add_argument('--seeds', nargs="+", type=int, default=None,
                        help='Optional seed list for isomorphism evaluation')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Optional epoch override for classification experiments')
    parser.add_argument('--cutoff', type=int, default=None,
                        help='Optional cutoff override for smoke/debug experiments')
    parser.add_argument('--limit_graphs', type=int, default=None,
                        help='Optional graph-count limit for smoke/debug experiments')
    parser.add_argument('--results_dir', type=str, default="results",
                        help='Directory for result artifacts')
    parser.add_argument('--logs_dir', type=str, default="logs",
                        help='Directory for log files')
    parser.add_argument('--model_dir', type=str, default="models",
                        help='Directory for temporary model checkpoints')
    #parser.add_argument('--path-type', type=str, default="all",
    #                    help='Which path-type to consider. Default to all ')

    args = parser.parse_args()

    # Return to synthetic directory in case we start script for script directory
    if os.getcwd()[-9:] != 'synthetic':
        os.chdir(os.path.dirname(os.getcwd()))

    os.makedirs(os.path.join(args.results_dir, args.dataset), exist_ok=True)
    os.makedirs(os.path.join(args.logs_dir, args.dataset), exist_ok=True)
    os.makedirs(os.path.join(args.model_dir, args.dataset), exist_ok=True)

    device = torch.device(args.device)

    now = "_" + "-".join(str(datetime.datetime.today()).split()).split('.')[0].replace(':', '.')
    logging.basicConfig(filename=os.path.join(args.logs_dir, args.dataset, args.dataset + now + '.log'), level=logging.INFO,
                        filemode="w")
    log = PrinterLogger(logging.getLogger(__name__))

    with open(os.path.join("configs", args.dataset + "_config.json"), "r") as f:
        config = json.load(f)
    if args.seeds is not None:
        config['cycles']["train_config"]["seeds"] = args.seeds
    if args.epochs is not None:
        config['cycles']["train_config"]["epochs"] = args.epochs
    if args.cutoff is not None:
        config['cycles']["dataset_config"]["cutoff"] = args.cutoff
        config['cycles']["model_config"]["cutoff"] = args.cutoff
    if args.limit_graphs is not None:
        config['cycles']["dataset_config"]["limit_graphs"] = args.limit_graphs

    results = defaultdict(dict)
    #path_types = [args.path_type] if not args.path_type == "all" else ["shortest_path", "all_shortest_paths",
    #                                                                   "all_simple_paths"]

    #for path_type in path_types:
    if config['task'] == 'iso':
        torch.set_default_dtype(torch.float64)

    #log.print_and_log(f"PROCESSING {path_type.upper()}")
    dataset_names = [args.dataset_name] if args.dataset_name is not None else DATASET_NAMES[args.dataset]
    for d_name in dataset_names:
        log.print_and_log(f"Model Name {d_name.upper()}")
        if args.dataset == 'SR25':
            config['cycles']["dataset_config"]['dataset_name'] = d_name
        load_start = time.perf_counter()
        dataset = DATASETS[args.dataset](**config['cycles']["dataset_config"])
        load_time_sec = time.perf_counter() - load_start
        num_cp, num_cc, preprocess_time_sec = _dataset_support_counts(dataset)
        results['cycles'][d_name] = MAIN_FUNC[config["task"]](
            dataset,
            config['cycles']["model_config"],
            config['cycles']["train_config"])
        timing_rows = [
            {
                "dataset": args.dataset,
                "graph_id": d_name,
                "task": config["task"],
                "stage": "load_and_preprocess",
                "seconds": load_time_sec,
                "num_graphs": len(dataset),
                "num_cp": num_cp,
                "num_cc": num_cc,
                "peak_gpu_mem_mb": _peak_gpu_mem_mb(),
            },
            {
                "dataset": args.dataset,
                "graph_id": d_name,
                "task": config["task"],
                "stage": "structural_support_preprocess_sum",
                "seconds": preprocess_time_sec,
                "num_graphs": len(dataset),
                "num_cp": num_cp,
                "num_cc": num_cc,
                "peak_gpu_mem_mb": _peak_gpu_mem_mb(),
            },
        ]
        if config["task"] == "iso":
            timing_rows.append({
                "dataset": args.dataset,
                "graph_id": d_name,
                "task": config["task"],
                "stage": "embedding_eval",
                "seconds": float(results['cycles'][d_name]['eval_time_sec'][0]),
                "num_graphs": len(dataset),
                "num_cp": num_cp,
                "num_cc": num_cc,
                "peak_gpu_mem_mb": _peak_gpu_mem_mb(),
            })
        elif config["task"] == "classification":
            timing_rows.append({
                "dataset": args.dataset,
                "graph_id": d_name,
                "task": config["task"],
                "stage": "train_eval",
                "seconds": float(np.asarray(results['cycles'][d_name]['train_time_sec']).sum()),
                "num_graphs": len(dataset),
                "num_cp": num_cp,
                "num_cc": num_cc,
                "peak_gpu_mem_mb": _peak_gpu_mem_mb(),
            })
        _write_timing_rows(timing_rows)

        if config["task"] == "classification":
            log.print_and_log(
                f"Train Avg {results['cycles'][d_name]['train'].mean():0.4f} Train Std {results['cycles'][d_name]['train'].std():0.4f}")
            log.print_and_log(
                f"Val Avg   {results['cycles'][d_name]['val'].mean():0.4f} Val Std   {results['cycles'][d_name]['val'].std():0.4f}")
            log.print_and_log(
                f"Test Avg  {results['cycles'][d_name]['test'].mean():0.4f} Test Std  {results['cycles'][d_name]['test'].std():0.4f}")

        elif config["task"] == "iso":
            log.print_and_log(f"Avg # of similar pairs: {results['cycles'][d_name]['n_sim_pairs'].mean()}")
            log.print_and_log(f"Std # of similar pairs: {results['cycles'][d_name]['n_sim_pairs'].std()}")

    with open(os.path.join(args.results_dir, args.dataset + "_results.pkl"), "wb") as f:
        pickle.dump(results, f)
