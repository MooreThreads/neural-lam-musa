"""Device and accelerator helpers supporting CUDA, MUSA, and CPU backends."""

from __future__ import annotations

# Standard library
import gc
from typing import Any, Optional, Union

# Third-party
import torch

try:
    import torch_musa  # noqa: F401
except ImportError:  # pragma: no cover - non-MUSA environments
    torch_musa = None  # type: ignore[assignment]

_MUSA_ACCELERATOR_REGISTERED = False


def is_musa_available() -> bool:
    """Return True when PyTorch MUSA support is installed and a device exists."""
    musa_mod = getattr(torch, "musa", None)
    return bool(musa_mod is not None and musa_mod.is_available())


def is_gpu_available() -> bool:
    """Return True when either a CUDA or MUSA GPU is available."""
    return torch.cuda.is_available() or is_musa_available()


def gpu_device_count() -> int:
    """Return the number of available GPU devices across CUDA and MUSA."""
    cuda_count = torch.cuda.device_count()
    if cuda_count > 0:
        return cuda_count
    if is_musa_available():
        return torch.musa.device_count()
    return 0


def default_accelerator_name() -> str:
    """Return the preferred PyTorch Lightning accelerator name."""
    if torch.cuda.is_available():
        return "cuda"
    if is_musa_available():
        register_musa_accelerator()
        return "musa"
    return "cpu"


def default_torch_device() -> torch.device:
    """Return the preferred torch.device (cuda, musa, or cpu)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if is_musa_available():
        return torch.device("musa")
    return torch.device("cpu")


def distributed_backend() -> str:
    """Return the preferred torch.distributed backend for the current device."""
    if torch.cuda.is_available():
        return "nccl"
    if is_musa_available():
        return "mccl"
    return "gloo"


def set_current_device(device: torch.device | int) -> None:
    """Set the current GPU device if running on CUDA or MUSA."""
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
    elif is_musa_available():
        torch.musa.set_device(device)


def register_musa_accelerator() -> bool:
    """Register MUSAAccelerator with PyTorch Lightning 2.x if MUSA is available.

    Also patches ``_AcceleratorConnector`` so that single-device MUSA training
    uses ``SingleDeviceStrategy(device=musa:i)`` instead of falling back to CPU,
    and so that ``accelerator='gpu'`` / ``accelerator='auto'`` can resolve to
    ``musa`` when CUDA is unavailable.

    Returns
    -------
    bool
        True if the MUSA accelerator is registered, False otherwise.
    """
    global _MUSA_ACCELERATOR_REGISTERED
    if _MUSA_ACCELERATOR_REGISTERED:
        return True
    if not is_musa_available():
        return False

    # Third-party
    import pytorch_lightning as pl
    from pytorch_lightning.accelerators import Accelerator, AcceleratorRegistry
    from pytorch_lightning.strategies import SingleDeviceStrategy
    from pytorch_lightning.trainer.connectors import (
        accelerator_connector as pl_accel_connector,
    )
    from pytorch_lightning.utilities.exceptions import MisconfigurationException

    class MUSAAccelerator(Accelerator):
        """PyTorch Lightning Accelerator for Moore Threads MUSA GPUs."""

        def setup_device(self, device: torch.device) -> None:
            """Bind the current process to the selected MUSA device."""
            if device.type != "musa":
                raise MisconfigurationException(
                    f"Device should be MUSA, got {device} instead"
                )
            torch.musa.set_device(device)

        def setup(self, trainer: pl.Trainer) -> None:
            """Prepare the MUSA device before training."""
            del trainer
            gc.collect()
            torch.musa.empty_cache()

        def get_device_stats(self, device: Any) -> dict[str, Any]:
            """Return memory statistics for the given MUSA device."""
            return torch.musa.memory_stats(device)

        def teardown(self) -> None:
            """Release cached MUSA memory on teardown."""
            gc.collect()
            torch.musa.empty_cache()

        @staticmethod
        def parse_devices(
            devices: Union[int, str, list[int]],
        ) -> Optional[list[int]]:
            """Parse device selection into a list of MUSA device indices."""
            total = torch.musa.device_count()
            if isinstance(devices, list):
                return [int(d) for d in devices]
            if isinstance(devices, int):
                if devices == -1:
                    return list(range(total))
                return list(range(devices))
            if isinstance(devices, str):
                cleaned = devices.strip()
                if cleaned in ("auto", "-1"):
                    return list(range(total))
                if "," in cleaned:
                    return [
                        int(part.strip())
                        for part in cleaned.split(",")
                        if part.strip()
                    ]
                count = int(cleaned)
                return list(range(total if count == -1 else count))
            return None

        @staticmethod
        def get_parallel_devices(devices: list[int]) -> list[torch.device]:
            """Map MUSA device indices to torch.device objects."""
            return [torch.device("musa", i) for i in devices]

        @staticmethod
        def auto_device_count() -> int:
            """Return the number of available MUSA devices."""
            return torch.musa.device_count()

        @staticmethod
        def is_available() -> bool:
            """Return True when at least one MUSA device is available."""
            return is_musa_available()

        @staticmethod
        def name() -> str:
            """Return the Lightning registry name for MUSA."""
            return "musa"

        @classmethod
        def register_accelerators(cls, accelerator_registry: Any) -> None:
            """Register MUSAAccelerator in the given registry."""
            accelerator_registry.register(
                cls.name(),
                cls,
                description=cls.__name__,
            )

    if "musa" not in AcceleratorRegistry:
        MUSAAccelerator.register_accelerators(AcceleratorRegistry)

    connector_cls = pl_accel_connector._AcceleratorConnector

    orig_choose_strategy = connector_cls._choose_strategy

    def _choose_strategy_with_musa(self: Any) -> Any:
        if (
            self._num_nodes_flag <= 1
            and self._parallel_devices
            and len(self._parallel_devices) == 1
            and (
                isinstance(self._accelerator_flag, MUSAAccelerator)
                or self._accelerator_flag == "musa"
            )
        ):
            return SingleDeviceStrategy(device=self._parallel_devices[0])
        return orig_choose_strategy(self)

    connector_cls._choose_strategy = _choose_strategy_with_musa  # type: ignore[method-assign]

    orig_choose_gpu = connector_cls._choose_gpu_accelerator_backend

    @staticmethod
    def _choose_gpu_with_musa() -> str:
        try:
            return orig_choose_gpu()
        except MisconfigurationException:
            if MUSAAccelerator.is_available():
                return "musa"
            raise

    connector_cls._choose_gpu_accelerator_backend = _choose_gpu_with_musa  # type: ignore[assignment]

    orig_choose_auto = connector_cls._choose_auto_accelerator

    @staticmethod
    def _choose_auto_with_musa() -> str:
        selected = orig_choose_auto()
        if selected == "cpu" and MUSAAccelerator.is_available():
            return "musa"
        return selected

    connector_cls._choose_auto_accelerator = _choose_auto_with_musa  # type: ignore[assignment]

    _MUSA_ACCELERATOR_REGISTERED = True
    return True
