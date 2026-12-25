"""The Phase 3 role tagger: a two-layer bidirectional LSTM over sentence vectors.

It reads a whole judgment's sentence vectors in order, forwards and backwards,
and scores the 13 roles for every sentence. Reading in both directions lets the
neighbours decide close cases: a sentence after "The petitioner submitted
that" is probably an argument, one just before the final order is probably
reasoning or the ruling.

All three models in the submitted vote have this shape (3,684,877 numbers):
  LSTM(768 -> 256 each way, 2 layers, dropout 0.25) -> dropout -> Linear(512 -> 13)
"""

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence


class ContextBiLSTM(nn.Module):
    """Two-layer bidirectional LSTM over a judgment's sentence vectors: one score per role for every sentence."""

    def __init__(self, input_dim=768, hidden_dim=256, n_layers=2, n_labels=13, dropout=0.25):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=n_layers, batch_first=True,
                            bidirectional=True, dropout=dropout if n_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(2 * hidden_dim, n_labels)

    def forward(self, features, lengths):
        """features: documents x sentences x 768 (zero-padded); lengths: real
        sentences per document. Returns documents x sentences x 13 scores."""
        # Packing makes the LSTM skip the padding, so a short document's
        # backward pass starts at its own last sentence.
        packed = pack_padded_sequence(features, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=features.shape[1])
        return self.classifier(self.dropout(out))


def collate_documents(docs, device):
    """Pads a list of documents into one batch: features, lengths and labels
    (-100 marks padding, or labels is None for unlabelled documents)."""
    features = pad_sequence([d["features"] for d in docs], batch_first=True, padding_value=0.0)
    lengths = torch.tensor([len(d["features"]) for d in docs], dtype=torch.long)
    labels = None
    if docs[0].get("labels") is not None:
        labels = pad_sequence([torch.tensor(d["labels"], dtype=torch.long) for d in docs],
                              batch_first=True, padding_value=-100).to(device)
    return features.to(device), lengths.to(device), labels


@torch.inference_mode()
def predict_documents(model, docs, device, batch_size=1):
    """The highest-scoring role index for every sentence, one list per document.
    One document at a time by default, as the notebooks predicted the test set."""
    model.eval()
    predictions = []
    for start in range(0, len(docs), batch_size):
        batch = docs[start:start + batch_size]
        features, lengths, _ = collate_documents(batch, device)
        best = model(features, lengths).argmax(-1).cpu()
        predictions.extend(best[i, :int(lengths[i])].tolist() for i in range(len(batch)))
    return predictions


def load_context_checkpoint(path, device="cpu"):
    """A saved tagger and its checkpoint dict.

    Reads all three notebook formats: the first notebook saved the weights as
    "context_state_dict" with the LSTM named "lstm"; the later two saved
    "model_state_dict" with it named "context". The scripts here save
    "model_state_dict" with the name "lstm".
    """
    saved = torch.load(path, map_location="cpu", weights_only=True)
    state = saved["context_state_dict"] if "context_state_dict" in saved else saved["model_state_dict"]
    state = {("lstm." + k[len("context."):] if k.startswith("context.") else k): v for k, v in state.items()}
    model = ContextBiLSTM(input_dim=state["lstm.weight_ih_l0"].shape[1],
                          hidden_dim=state["lstm.weight_hh_l0"].shape[1],
                          n_labels=state["classifier.weight"].shape[0])
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), saved
