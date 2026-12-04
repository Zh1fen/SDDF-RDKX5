"""Encode SDDF's evaluation labels with the YOLO-World text encoder."""
import json
from pathlib import Path
import torch
import numpy as np
from transformers import AutoTokenizer, CLIPTextModelWithProjection

WORK = Path(__file__).resolve().parent
ROOT = WORK.parent

def main():
    torch.set_num_threads(4)
    reference = json.loads((WORK / "yolo-world-official-embeddings.json").read_text())
    labels = json.loads((ROOT / "web/labels.json").read_text())
    originals = json.loads((ROOT / "downloads/ovcod/texts/generated_class_texts_id.json").read_text())
    assert [originals[str(i)][0] for i in range(len(labels))] == labels
    tokenizer = AutoTokenizer.from_pretrained(WORK / "clip", local_files_only=True)
    model = CLIPTextModelWithProjection.from_pretrained(WORK / "clip", local_files_only=True).eval()
    key = list(reference)
    tokens = tokenizer(key + labels, padding=True, return_tensors="pt")
    with torch.inference_mode():
        features = model(**tokens).text_embeds.cpu().numpy()
    reference_vectors = np.asarray(list(reference.values()), dtype=np.float32).reshape(len(key), -1)
    refs_norm = np.linalg.norm(reference_vectors, axis=1)
    feature_norm = np.linalg.norm(features, axis=1)
    test = np.sum(reference_vectors * features[:len(key)], axis=1) / (refs_norm * feature_norm[:len(key)])
    print("Published norms", np.min(refs_norm), np.median(refs_norm), np.max(refs_norm))
    print("Computed norms", np.min(feature_norm), np.median(feature_norm), np.max(feature_norm))
    print("Reference cosine min/median/max", np.min(test), np.median(test), np.max(test))
    print("Lowest cosine", [(key[i], float(test[i])) for i in np.argsort(test)[:8]])
    # Only use this surrogate if the model and feature normalization match the published vectors.
    assert min(test) > 0.999
    selected = features[len(key):]
    if np.allclose(refs_norm, 1, atol=0.001):
        selected = selected / feature_norm[len(key):, None]
    else:
        assert np.allclose(refs_norm, feature_norm[:len(key)], rtol=0.002)
    encoded = dict(zip(labels, selected.tolist()))
    (ROOT / "web/yolo-world-ovcod87-embeddings.json").write_text(
        json.dumps(encoded, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
