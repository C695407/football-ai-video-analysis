"""Local GPU probe. Fakes stand in for torch so CI does not need a CUDA device."""

from __future__ import annotations

from pathlib import Path

import pytest

from football_ai.errors import MissingDependencyError
from football_ai.web.gpu import format_vram_bytes, probe_local_gpu

_EIGHT_GB = 8 * 1024**3
_GPU_NAME = "NVIDIA GeForce RTX 5060 Laptop GPU"


class _Props:
    def __init__(self, total_memory: object):
        self.total_memory = total_memory


class _Cuda:
    def __init__(
        self,
        *,
        available: object = True,
        count: object = 1,
        names: dict[int, object] | None = None,
        memory: dict[int, object] | None = None,
        current: object = 0,
    ):
        self.available = available
        self.count = count
        self.names = {} if names is None else names
        self.memory = {} if memory is None else memory
        self.current = current
        self.calls: list[object] = []

    def is_available(self) -> object:
        self.calls.append("is_available")
        if self.available == "raise":
            raise RuntimeError("driver")
        return self.available

    def device_count(self) -> object:
        self.calls.append("device_count")
        if self.count == "raise":
            raise RuntimeError("count")
        return self.count

    def get_device_name(self, index: int) -> object:
        self.calls.append(("get_device_name", index))
        value = self.names.get(index)
        if value == "raise":
            raise RuntimeError("name")
        return value

    def get_device_properties(self, index: int) -> object:
        self.calls.append(("get_device_properties", index))
        value = self.memory.get(index)
        if value == "raise":
            raise RuntimeError("props")
        if isinstance(value, dict):
            return value
        return _Props(value)

    def current_device(self) -> object:
        self.calls.append("current_device")
        if self.current == "raise":
            raise RuntimeError("current")
        return self.current

    def set_device(self, index: int) -> None:
        raise AssertionError(f"probe selected device {index}")


class _Torch:
    def __init__(self, cuda: _Cuda, version: object = "12.8"):
        self.cuda = cuda
        self.version = type("Version", (), {"cuda": version})()


def _names_called(cuda: _Cuda) -> bool:
    return any(isinstance(call, tuple) and call[0] == "get_device_name" for call in cuda.calls)


def test_missing_torch_is_unavailable_and_lists_no_device():
    def missing() -> object:
        raise ImportError("no torch")

    status = probe_local_gpu(importer=missing)
    assert status.available is False
    assert status.device_count == 0
    assert status.devices == ()
    assert status.cuda_version is None
    assert status.selected_device == "cpu"
    assert status.selected_index is None
    assert status.reason == "torch_missing"
    assert status.as_dict()["devices"] == []
    assert "显卡" in status.message
    assert "没有写成有显卡" in status.message


def test_dependency_error_and_import_failure_do_not_invent_a_gpu():
    def missing() -> object:
        raise MissingDependencyError("torch is not installed")

    status = probe_local_gpu(importer=missing)
    assert status.reason == "torch_missing"
    assert status.devices == ()

    def broken() -> object:
        raise OSError("libcuda missing")

    failed = probe_local_gpu(importer=broken)
    assert failed.reason == "probe_failed"
    assert failed.available is False
    assert failed.as_dict()["devices"] == []
    assert failed.selected_device == "cpu"


def test_cpu_torch_reports_the_build_version_without_listing_a_device():
    cuda = _Cuda(available=False, names={0: "Should Not Appear"}, memory={0: _EIGHT_GB})
    status = probe_local_gpu(_Torch(cuda, version="12.4"))
    assert status.available is False
    assert status.device_count == 0
    assert status.devices == ()
    assert status.cuda_version == "12.4"
    assert status.selected_device == "cpu"
    assert status.reason == "cuda_unavailable"
    assert "12.4" in status.message
    assert "没有写成有显卡" in status.message
    assert "Should Not Appear" not in status.message
    assert not _names_called(cuda)
    assert "device_count" not in cuda.calls
    payload = status.as_dict()
    assert payload["devices"] == []
    assert "Should Not Appear" not in str(payload)


def test_cuda_check_that_raises_lists_no_device():
    cuda = _Cuda(available="raise", names={0: _GPU_NAME})
    status = probe_local_gpu(_Torch(cuda))
    assert status.available is False
    assert status.devices == ()
    assert status.selected_device == "cpu"
    assert not _names_called(cuda)


def test_available_true_with_zero_devices_does_not_invent_one():
    cuda = _Cuda(available=True, count=0, names={0: _GPU_NAME})
    status = probe_local_gpu(_Torch(cuda))
    assert status.available is False
    assert status.reason == "cuda_unavailable"
    assert status.devices == ()
    assert not _names_called(cuda)


def test_absurd_or_broken_device_count_lists_no_device():
    for count in (True, -1, 65, "raise", 1.0):
        cuda = _Cuda(count=count, names={0: _GPU_NAME})
        status = probe_local_gpu(_Torch(cuda))
        assert status.available is False, count
        assert status.reason == "probe_failed"
        assert status.devices == ()
        assert not _names_called(cuda)


def test_one_cuda_device_reports_name_vram_version_and_default_hint():
    cuda = _Cuda(
        names={0: f"  {_GPU_NAME}  "},
        memory={0: _EIGHT_GB},
        current=0,
    )
    status = probe_local_gpu(_Torch(cuda, version="12.8"))
    assert status.available is True
    assert status.device_count == 1
    assert status.cuda_version == "12.8"
    assert status.selected_device == "cuda"
    assert status.selected_index == 0
    assert status.reason is None
    assert status.message == ""
    device = status.devices[0]
    assert device.index == 0
    assert device.name == _GPU_NAME
    assert device.total_vram_bytes == _EIGHT_GB
    assert device.vram_label == "8.0 GB"
    assert status.as_dict()["devices"] == [
        {"index": 0, "name": _GPU_NAME, "total_vram_bytes": _EIGHT_GB}
    ]
    assert "set_device" not in cuda.calls


def test_second_device_can_omit_a_name_and_vram_without_being_renamed():
    cuda = _Cuda(
        count=2,
        names={0: "NVIDIA A100", 1: "raise"},
        memory={0: {"total_memory": 1024**3}, 1: True},
        current=1,
    )
    status = probe_local_gpu(_Torch(cuda, version="not a version"))
    assert status.available is True
    assert status.cuda_version is None
    assert status.selected_index == 1
    assert status.devices[0].name == "NVIDIA A100"
    assert status.devices[0].total_vram_bytes == 1024**3
    assert status.devices[0].vram_label == "1.0 GB"
    assert status.devices[1].index == 1
    assert status.devices[1].name is None
    assert status.devices[1].total_vram_bytes is None
    assert status.devices[1].vram_label == "未知"


def test_unknown_name_and_vram_stay_blank():
    cuda = _Cuda(
        names={0: "bad\nname"},
        memory={0: -1},
        current=9,
    )
    status = probe_local_gpu(_Torch(cuda, version=None))
    assert status.available is True
    assert status.cuda_version is None
    assert status.selected_index == 0
    assert status.devices[0].name is None
    assert status.devices[0].total_vram_bytes is None


def test_current_device_failure_still_lists_the_real_device_at_index_zero():
    cuda = _Cuda(names={0: _GPU_NAME}, memory={0: 0}, current="raise")
    status = probe_local_gpu(_Torch(cuda))
    assert status.available is True
    assert status.selected_index == 0
    assert status.devices[0].name == _GPU_NAME
    assert status.devices[0].total_vram_bytes == 0
    assert status.devices[0].vram_label == "0.0 GB"


def test_vram_label_does_not_replace_an_unknown_size():
    assert format_vram_bytes(None) == "未知"
    assert format_vram_bytes(0) == "0.0 GB"


def test_this_machine_probe_does_not_invent_a_device_and_is_cached():
    status = probe_local_gpu()
    assert probe_local_gpu() is status
    try:
        import torch
    except ImportError:
        torch = None
    if torch is None:
        assert status.reason == "torch_missing"
        assert status.available is False
        assert status.device_count == 0
        assert status.devices == ()
        assert status.selected_device == "cpu"
        return
    from football_ai.detection.device import cuda_is_available

    if not cuda_is_available(torch):
        assert status.available is False
        assert status.devices == ()
        assert status.device_count == 0
        assert status.selected_device == "cpu"
        return
    assert status.available is True
    assert status.device_count == len(status.devices)
    assert status.selected_device == "cuda"
    for device in status.devices:
        assert device.name == torch.cuda.get_device_name(device.index)


def test_a_fake_probe_does_not_replace_the_real_cached_result():
    real = probe_local_gpu()
    cuda = _Cuda(names={0: _GPU_NAME}, memory={0: _EIGHT_GB})
    fake = probe_local_gpu(_Torch(cuda))
    assert fake.available is True
    assert fake.devices[0].name == _GPU_NAME
    assert probe_local_gpu() is real


def test_settings_and_status_render_a_probed_gpu_without_changing_pairing(tmp_path: Path):
    pytest.importorskip("starlette")
    pytest.importorskip("httpx2")
    from football_ai.web.server import create_app
    from tests.local_client import open_client

    cuda = _Cuda(names={0: _GPU_NAME}, memory={0: _EIGHT_GB}, current=0)
    status = probe_local_gpu(_Torch(cuda, version="12.8"))
    app = create_app(tmp_path, gpu_status=status)
    with open_client(app) as client:
        page = client.get("/settings")
        body = client.get("/api/local/status").json()
        analyze = client.get("/analyze")
    assert body["pairing_state"] == "unpaired"
    assert body["session"] is False
    assert body["gpu"]["available"] is True
    assert body["gpu"]["device_count"] == 1
    assert body["gpu"]["devices"] == [
        {"index": 0, "name": _GPU_NAME, "total_vram_bytes": _EIGHT_GB}
    ]
    assert body["gpu"]["cuda_version"] == "12.8"
    assert body["gpu"]["selected_device"] == "cuda"
    assert body["gpu"]["selected_index"] == 0
    assert body["gpu"]["reason"] is None
    assert "token" not in body
    text = page.text
    assert 'data-gpu-available="true"' in text
    assert 'data-gpu-count="1"' in text
    assert 'data-gpu-selected="cuda"' in text
    assert 'data-gpu-selected-index>0<' in text
    assert 'data-cuda-version>12.8<' in text
    assert _GPU_NAME in text
    assert "8.0 GB" in text
    assert "尚未实现" not in text
    assert "未连接" not in text
    assert 'data-pairing="unpaired"' in text
    assert "开始配对" in text
    assert "不是云端账号" in text
    assert "留空则沿用配置" in text
    assert 'value="auto"' in analyze.text
    assert 'value="cpu"' in analyze.text
    assert 'value="cuda"' in analyze.text
    assert _GPU_NAME not in analyze.text


def test_settings_shows_torch_missing_without_a_device_name(tmp_path: Path):
    pytest.importorskip("starlette")
    pytest.importorskip("httpx2")
    from football_ai.web.server import create_app
    from tests.local_client import open_client

    def missing() -> object:
        raise ImportError("no torch")

    status = probe_local_gpu(importer=missing)
    app = create_app(tmp_path, gpu_status=status)
    with open_client(app) as client:
        page = client.get("/settings")
        body = client.get("/api/local/status").json()
    assert body["gpu"]["available"] is False
    assert body["gpu"]["devices"] == []
    assert body["gpu"]["device_count"] == 0
    assert body["gpu"]["selected_device"] == "cpu"
    assert body["gpu"]["reason"] == "torch_missing"
    text = page.text
    assert 'data-gpu-available="false"' in text
    assert 'data-gpu-selected="cpu"' in text
    assert "未安装 PyTorch" in text
    assert "没有写成有显卡" in text
    assert "尚未实现" not in text
    assert "未连接" not in text
    assert "开始配对" in text
    assert _GPU_NAME not in text


def test_status_stays_up_when_the_probe_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("starlette")
    pytest.importorskip("httpx2")
    import football_ai.web.server as server
    from tests.local_client import open_client

    def boom(*args: object, **kwargs: object) -> object:
        raise RuntimeError("cuda init")

    monkeypatch.setattr(server, "probe_local_gpu", boom)
    app = server.create_app(tmp_path)
    with open_client(app) as client:
        status = client.get("/api/local/status")
        page = client.get("/settings")
    assert status.status_code == 200
    gpu = status.json()["gpu"]
    assert gpu["available"] is False
    assert gpu["devices"] == []
    assert gpu["device_count"] == 0
    assert gpu["selected_device"] == "cpu"
    assert gpu["reason"] == "probe_failed"
    assert status.json()["pairing_state"] == "unpaired"
    assert page.status_code == 200
    assert "显卡探测失败" in page.text
    assert "没有写成有显卡" in page.text
