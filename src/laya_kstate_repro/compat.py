"""Apply the recorded Transformers 5 compatibility shim for the KSE branch."""
from hashlib import sha256
from pathlib import Path

PATCH_ID = "modernbert_attention_heads_from_config_v1"
OLD = "values = attn.Wqkv(normalized).view(batch, length, 3, attn.num_heads, attn.head_dim)"
NEW = """num_heads = getattr(attn, "num_heads", None)
    if num_heads is None:
        num_heads = getattr(getattr(attn, "config", None), "num_attention_heads", None)
    if not isinstance(num_heads, int) or num_heads < 1:
        raise RuntimeError("could not resolve ModernBERT attention head count")
    values = attn.Wqkv(normalized).view(batch, length, 3, num_heads, attn.head_dim)"""
PATCH_SHA256 = sha256(NEW.encode("utf-8")).hexdigest()


def apply_transformers_5_kse_compat(path):
    """Apply the idempotent compatibility edit and return its identifier and digest."""
    path = Path(path)
    source = path.read_text()
    if OLD in source:
        path.write_text(source.replace(OLD, NEW))
    elif NEW not in source:
        raise RuntimeError("Could not identify the KSE ModernBERT QKV reshape line")
    return PATCH_ID, PATCH_SHA256
