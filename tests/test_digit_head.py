"""CPU checks for the digit-row lm_head delta (tiny random Qwen2, fp32)."""
import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

from rlcr_exact import digit_head as dh
from rlcr_exact.trie_score import build_trie, candidate_logps

IDS = [3, 7, 11]


def tiny_peft(seed=0):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=128, attn_implementation="sdpa",
                      tie_word_embeddings=False)
    m = Qwen2ForCausalLM(cfg).eval()
    return get_peft_model(m, LoraConfig(r=2, lora_alpha=2, target_modules=["q_proj", "v_proj"]))


def test_delta_equals_row_update_and_only_digit_rows_train():
    model = tiny_peft()
    w0 = model.get_base_model().lm_head.weight.detach().clone()
    head = dh.install(model, IDS)
    assert head.delta.requires_grad and not head.base.weight.requires_grad
    torch.manual_seed(1)
    with torch.no_grad():
        head.delta.normal_(std=0.1)
    ids = torch.tensor([[1, 5, 9, 2, 4]])
    got = model(input_ids=ids).logits  # through peft -> base -> DigitHead
    h = model.get_base_model().model(input_ids=ids).last_hidden_state
    w = w0.clone(); w[IDS] += head.delta.detach()
    torch.testing.assert_close(got, h @ w.T, rtol=1e-5, atol=1e-5)
    # the trie scorer reaches the head through model.lm_head
    lp = candidate_logps(model, [1, 5, 9], build_trie([[3], [7, 2]]))
    assert torch.isfinite(lp).all()
    # gradient: only the digit columns of the logits depend on delta
    loss = got[0, -1, 20].float() + got[0, -1, 7].float()
    loss.backward()
    g = head.delta.grad
    assert g[1].abs().sum() > 0 and g[0].abs().sum() == 0 and g[2].abs().sum() == 0


def test_save_load_and_patch_rows(tmp_path):
    model = tiny_peft()
    head = dh.install(model, IDS)
    with torch.no_grad():
        head.delta.normal_(std=0.1)
    head.save(tmp_path)
    other = dh.install(tiny_peft(), IDS)
    assert other.load(tmp_path)
    torch.testing.assert_close(other.delta, head.delta)
    # in-place patch of an engine's (padded) weight, then restore
    w = torch.cat([head.base.weight.detach().clone(), torch.zeros(4, 32)])
    w_orig = w.clone()
    orig = dh.patch_rows(w, str(tmp_path))
    torch.testing.assert_close(w[IDS], w_orig[IDS] + head.delta.detach())
    torch.testing.assert_close(w[:3], w_orig[:3])
    assert set(orig) == set(IDS)
    orig = dh.patch_rows(w, str(tmp_path), orig)  # patching again does not stack
    torch.testing.assert_close(w[IDS], w_orig[IDS] + head.delta.detach())
    dh.patch_rows(w, None, orig)
    torch.testing.assert_close(w, w_orig)


def test_unwrap_gives_frozen_head():
    model = tiny_peft()
    base_head = model.get_base_model().lm_head
    head = dh.install(model, IDS)
    assert dh.unwrap(head) is base_head and dh.unwrap(base_head) is base_head
