import json
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from seqeval.metrics import f1_score, precision_score, recall_score, classification_report

from data_utils.phoner import NerVocab, PhoNER, collate_fn
from models.classifiers.bilstm import BiLstmModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def evaluate(model, loader, vocab):
    model.eval()
    trues, preds = [], []
    for item in loader:
        logits = model(item["input_ids"].to(device), item["lengths"])
        predicted = logits.argmax(-1).cpu()
        for i, length in enumerate(item["lengths"].tolist()):
            trues.append([vocab.i2t[tag] for tag in item["label"][i, :length].tolist()])
            preds.append([vocab.i2t[tag] for tag in predicted[i, :length].tolist()])
    return trues, preds


def run_ner():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    result_dir = Path(__file__).resolve().parent / "Results"
    result_dir.mkdir(exist_ok=True)
    Path("checkpoints").mkdir(exist_ok=True)
    vocab = NerVocab("datasets/PhoNER/train.json")
    train_dataset = PhoNER("datasets/PhoNER/train.json", vocab)
    dev_dataset = PhoNER("datasets/PhoNER/dev.json", vocab)
    test_dataset = PhoNER("datasets/PhoNER/test.json", vocab)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)
    dev_loader = DataLoader(dev_dataset, batch_size=32, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=32, collate_fn=collate_fn)
    model = BiLstmModel(len(vocab.w2i), 256, 5, len(vocab.t2i)).to(device)
    path = Path("checkpoints/bilstm.pth")
    metrics_path = result_dir / "bilstm_metrics.json"
    if metrics_path.exists() and path.exists():
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    epoch, best_f1, best_epoch, patience = 0, -1, 0, 0
    history = []
    while True:
        epoch += 1
        model.train()
        running_loss = []
        for item in train_loader:
            inputs = item["input_ids"].to(device)
            labels = item["label"].to(device)
            logits = model(inputs, item["lengths"])
            loss = loss_fn(logits.reshape(-1, len(vocab.t2i)), labels.reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss.append(loss.item())
        trues, preds = evaluate(model, dev_loader, vocab)
        f1 = f1_score(trues, preds)
        history.append({"epoch": epoch, "train_loss": float(np.mean(running_loss)), "dev_f1": f1})
        pd.DataFrame(history).to_csv(result_dir / "bilstm_history.csv", index=False)
        print(f"bilstm | epoch {epoch} | loss {np.mean(running_loss):.4f} | dev F1 {f1:.4f}", flush=True)
        if f1 > best_f1:
            best_f1, best_epoch, patience = f1, epoch, 0
            torch.save(model.state_dict(), path)
        else:
            patience += 1
        if patience == 5:
            break

    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    trues, preds = evaluate(model, test_loader, vocab)
    report = classification_report(trues, preds, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(result_dir / "bilstm_report.csv")
    (result_dir / "bilstm_predictions.json").write_text(json.dumps({"true": trues, "pred": preds}, ensure_ascii=False), encoding="utf-8")
    metrics = {"model": "bilstm", "n_layer": 5, "hidden_size": 256,
               "bidirectional": True, "train_count": len(train_dataset),
               "dev_count": len(dev_dataset), "test_count": len(test_dataset),
               "epochs": epoch, "best_epoch": best_epoch, "dev_f1": best_f1,
               "test_precision": precision_score(trues, preds),
               "test_recall": recall_score(trues, preds), "test_f1_entity": f1_score(trues, preds),
               "device": str(device)}
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(metrics, flush=True)
    return metrics


if __name__ == "__main__":
    run_ner()
