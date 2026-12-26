# SPDX-License-Identifier: BSD-3-Clause

def aborts_on_mps(call):
    """MPS rejects incompatible masks and head counts, and cannot resize batch norm output."""
    op, arguments = call["op"], call["args"]
    if op == "scaled_dot_product_attention":
        has_both = arguments.get("is_causal") and arguments.get("attn_mask") is not None
        heads = [arguments[name]["size"][-3:-2] for name in ("key", "value")]
        return has_both or heads[0] != heads[1]
    if op == "native_batch_norm.out":
        return arguments["out"]["size"] != arguments["input"]["size"]
    return False
