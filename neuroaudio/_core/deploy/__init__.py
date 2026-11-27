"""Deployment boundary: the spiking stage runs on a device, everything else on the host."""

from .backends import (
    DeployedPipeline,
    DeploymentReport,
    HostDevice,
    NeuroDevice,
    export_snn_deployment,
    get_device,
    host_only_fallback,
    list_devices,
    quantize_module,
    register_device,
)

__all__ = [
    "DeployedPipeline",
    "DeploymentReport",
    "HostDevice",
    "NeuroDevice",
    "export_snn_deployment",
    "get_device",
    "host_only_fallback",
    "list_devices",
    "quantize_module",
    "register_device",
]
