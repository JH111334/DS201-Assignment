import json
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from assignment_1 import train, evaluate
from data_utils.uit_vsfc import UIT_VSFC, Vocab, collate_fn
from models.classifiers.lstm import LstmModel
from models.classifiers.gru import GruModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_classifier(name):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    result_dir = Path(__file__).resolve().parent / "Results"
    result_dir.mkdir(exist_ok=True)
    Path("checkpoints").mkdir(exist_ok=True)
    vocab = Vocab("datasets/UIT-VSFC/UIT-VSFC-train.json")
    train_dataset = UIT_VSFC("datasets/UIT-VSFC/UIT-VSFC-train.json", vocab)
    dev_dataset = UIT_VSFC("datasets/UIT-VSFC/UIT-VSFC-dev.json", vocab)
    test_dataset = UIT_VSFC("datasets/UIT-VSFC/UIT-VSFC-test.json", vocab)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)
    dev_loader = DataLoader(dev_dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=32, collate_fn=collate_fn)
    model_class = LstmModel if name == "lstm" else GruModel
    model = model_class(vocab.len, 256, 5, vocab.n_labels, padding_idx=0).to(device)
    path = Path("checkpoints") / (name + ".pth")
    metrics_path = result_dir / (name + "_metrics.json")
    if metrics_path.exists() and path.exists():
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss().to(device)
    epoch, best_f1, patience, best_epoch = 0, -1, 0, 0
    history = []
    while True:
        epoch += 1
        loss = train(model, train_loader, epoch, loss_fn, optimizer)
        f1 = evaluate(model, dev_loader, epoch)
        history.append({"epoch": epoch, "train_loss": loss, "dev_f1": f1})
        pd.DataFrame(history).to_csv(result_dir / (name + "_history.csv"), index=False)
        print(f"{name} | epoch {epoch} | loss {loss:.4f} | dev F1 {f1:.4f}", flush=True)
        if f1 > best_f1:
            best_f1, best_epoch, patience = f1, epoch, 0
            torch.save(model.state_dict(), path)
        else:
            patience += 1
        if patience == 5:
            break

    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    trues, preds = [], []
    with torch.no_grad():
        for item in test_loader:
            logits = model(item["input_ids"].to(device), item["lengths"])
            trues.extend(item["label"].tolist())
            preds.extend(logits.argmax(-1).cpu().tolist())
    labels = list(range(vocab.n_labels))
    report = classification_report(trues, preds, labels=labels, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(result_dir / (name + "_report.csv"))
    pd.DataFrame(confusion_matrix(trues, preds, labels=labels)).to_csv(result_dir / (name + "_confusion.csv"), index=False)
    pd.DataFrame({"true": trues, "pred": preds}).to_csv(result_dir / (name + "_predictions.csv"), index=False)
    metrics = {"model": name, "label_key": "topic", "n_layer": 5, "hidden_size": 256,
               "train_count": len(train_dataset), "dev_count": len(dev_dataset),
               "test_count": len(test_dataset), "epochs": epoch, "best_epoch": best_epoch,
               "dev_f1": best_f1, "test_f1_macro": f1_score(trues, preds, average="macro"),
               "device": str(device)}
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(metrics, flush=True)
    return metrics


if __name__ == "__main__":
    for name in ["lstm", "gru"]:
        run_classifier(name)
