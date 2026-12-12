import pytest
import torch

from pdsliceleak.model import CNNBlock, CosineWindowAttention, SwinBlock, TransBlock, TransPDNet


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return TransPDNet().eval()


def test_output_shape(model):
    assert model(torch.rand(4, 3, 64, 64)).shape == (4, 2)


def test_fused_feature_shapes(model):
    x = torch.rand(2, 3, 64, 64)
    stages = model.stage_features(x)
    assert [s.shape for s in stages] == [(2, 192)] * 4  # 64 Trans + 128 CNN per stage (Table 4)
    assert model.features(x).shape == (2, 768)


def test_cnn_block_map_sizes():
    cnn = CNNBlock()
    feats, maps = cnn(torch.rand(2, 3, 64, 64), return_maps=True)
    assert [m.shape[-1] for m in maps] == [62, 29, 12, 4]  # paper: 62, 29, 12, 4
    assert maps[0].flatten(1).shape[1] == 246016  # paper: flattened first layer
    assert all(m.shape[1] == 64 for m in maps)
    assert [f.shape for f in feats] == [(2, 128)] * 4


def test_trans_block_stages():
    trans = TransBlock()
    assert trans.resolutions == [16, 8, 4, 2]
    assert [len(s) for s in trans.stages] == [2, 2, 6, 2]
    assert [f.shape for f in trans(torch.rand(2, 3, 64, 64))] == [(2, 64)] * 4


def test_cosine_scores_are_bounded():
    attn = CosineWindowAttention(dim=64, window_size=4, num_heads=2, rel_pos_bias=False)
    q, k = torch.randn(3, 2, 16, 32) * 50, torch.randn(3, 2, 16, 32)
    s = attn.scores(q, k)
    assert s.shape == (3, 2, 16, 16)
    assert s.abs().max() <= 1 + 1e-5
    assert torch.allclose(attn.scores(q, q).diagonal(dim1=-2, dim2=-1), torch.ones(3, 2, 16), atol=1e-5)


def test_shift_mask_blocks_wrapped_regions():
    block = SwinBlock(dim=64, resolution=16, num_heads=2, window_size=4, shift=2)
    mask = block.attn_mask
    assert mask.shape == (16, 16, 16)  # 16 windows of 4 x 4 tokens
    assert mask[0].min() == 1  # interior window: no wrapped tokens
    assert mask[-1].min() == 0  # corner window mixes wrapped regions


@pytest.mark.parametrize("branches, fused", [("cnn", 512), ("trans", 256)])
def test_ablation_variants(branches, fused):
    m = TransPDNet(branches=branches).eval()
    assert m.fused_dim == fused
    assert m(torch.rand(2, 3, 64, 64)).shape == (2, 2)


def test_backward_pass():
    m = TransPDNet()
    loss = torch.nn.functional.cross_entropy(m(torch.rand(4, 3, 64, 64)), torch.tensor([0, 1, 0, 1]))
    loss.backward()
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad)
