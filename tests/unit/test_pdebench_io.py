"""Check split isolation and the amount of data read from HDF5."""

import h5py
import numpy as np
import pytest
import torch

from datasets.pdebench import PDEBenchBase, _load_case_tensor


@pytest.mark.parametrize("layout", ["group", "tensor"])
def test_validation_first_uses_training_statistics(tmp_path, layout):
    path = tmp_path / "data.h5"
    samples = np.array([[[1, 3]], [[5, 7]], [[9, 11]]], dtype=np.float32)
    with h5py.File(path, "w") as f:
        if layout == "group":
            for i, field in enumerate(samples):
                f.create_group(str(i))["u"] = field
        else:
            f["tensor"] = samples
    (tmp_path / "train.txt").write_text("0\n1")
    (tmp_path / "val.txt").write_text("2")
    val = PDEBenchBase(path, ["u"], "val", tmp_path, normalize=True)
    assert val.norm_stats == pytest.approx({"u_mean": 4, "u_std": np.sqrt(5)})
    torch.testing.assert_close(val[0]["target"], torch.tensor([[[5., 7.]]]) / 5**0.5)
    train = PDEBenchBase(path, ["u"], "train", tmp_path, normalize=True)
    assert train.norm_stats == val.norm_stats


@pytest.mark.parametrize("train_ids", [None, "", "missing"])
def test_missing_training_cases_do_not_poison_cache(tmp_path, train_ids):
    path = tmp_path / "data.h5"
    with h5py.File(path, "w") as f:
        f.create_group("heldout")["u"] = np.ones((2, 2))
    (tmp_path / "val.txt").write_text("heldout")
    if train_ids is not None:
        (tmp_path / "train.txt").write_text(train_ids)
    with pytest.raises(ValueError, match="training"):
        PDEBenchBase(path, ["u"], "val", tmp_path, normalize=True)
    assert not (tmp_path / "norm_stat.npz").exists()


@pytest.mark.parametrize("shape,index", [
    ((5, 2, 3), -1),
    ((2, 5, 1, 2, 3), (1, -1)),
])
def test_read_only_last_frame(shape, index):
    data = np.arange(np.prod(shape)).reshape(shape)

    class Dataset:
        ndim = len(shape)

        def __getitem__(self, item):
            assert item == index
            return data[item]

    h5 = {"tensor": Dataset()} if len(shape) == 5 else {"1": {"u": Dataset()}}
    x = _load_case_tensor(h5, "1", ["u"])
    assert x.dtype == torch.float32
    np.testing.assert_array_equal(x.numpy(), data[index].reshape(1, 2, 3))


def test_final_frame_from_compressed_hdf5(tmp_path):
    values = np.arange(2 * 4 * 3 * 7).reshape(2, 4, 3, 7)
    with h5py.File(tmp_path / "frames.h5", "w") as h5:
        group = h5.create_group("1")
        group.create_dataset("u", data=values[1], compression="gzip")
        group.create_dataset("v", data=-values[1], compression="gzip")
        fields = _load_case_tensor(h5, "1", ["u", "v"])
        expected = np.stack([values[1, -1], -values[1, -1]])
        np.testing.assert_array_equal(fields.numpy(), expected)
        h5.create_dataset("tensor", data=values[:, :, None], compression="gzip")
        fields = _load_case_tensor(h5, "1", ["u"])
        np.testing.assert_array_equal(fields.numpy(), expected[:1])
