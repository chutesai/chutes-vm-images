#!/usr/bin/python3
"""Run one real GPU kernel using the image's CUDA driver, without a toolkit.

Invoke as the application user over the normal attested VM SSH connection.
This is an application functionality check, not an attestation verifier.
Driver API: https://docs.nvidia.com/cuda/cuda-driver-api/index.html
"""

import ctypes as c
import json

PTX = b"""
.version 8.0
.target sm_80
.address_size 64
.visible .entry add_one(.param .u64 destination) {
    .reg .b64 %address;
    .reg .b32 %value;
    ld.param.u64 %address, [destination];
    ld.global.u32 %value, [%address];
    add.u32 %value, %value, 1;
    st.global.u32 [%address], %value;
    ret;
}
"""


def run():
    cuda = c.CDLL("libcuda.so.1")
    signatures = {
        "cuInit": [c.c_uint],
        "cuDeviceGet": [c.POINTER(c.c_int), c.c_int],
        "cuDeviceGetName": [c.c_void_p, c.c_int, c.c_int],
        "cuDevicePrimaryCtxRetain": [c.POINTER(c.c_void_p), c.c_int],
        "cuDevicePrimaryCtxRelease_v2": [c.c_int],
        "cuCtxSetCurrent": [c.c_void_p],
        "cuCtxSynchronize": [],
        "cuMemAlloc_v2": [c.POINTER(c.c_uint64), c.c_size_t],
        "cuMemFree_v2": [c.c_uint64],
        "cuMemcpyHtoD_v2": [c.c_uint64, c.c_void_p, c.c_size_t],
        "cuMemcpyDtoH_v2": [c.c_void_p, c.c_uint64, c.c_size_t],
        "cuModuleLoadData": [c.POINTER(c.c_void_p), c.c_void_p],
        "cuModuleUnload": [c.c_void_p],
        "cuModuleGetFunction": [c.POINTER(c.c_void_p), c.c_void_p, c.c_char_p],
        "cuLaunchKernel": [
            c.c_void_p,
            *([c.c_uint] * 7),
            c.c_void_p,
            c.POINTER(c.c_void_p),
            c.POINTER(c.c_void_p),
        ],
    }
    for name, args in signatures.items():
        function = getattr(cuda, name)
        function.argtypes = args
        function.restype = c.c_int

    def call(name, *args):
        result = getattr(cuda, name)(*args)
        if result:
            raise RuntimeError(f"{name} returned CUDA error {result}")

    device, context = c.c_int(), c.c_void_p()
    module, function, memory = c.c_void_p(), c.c_void_p(), c.c_uint64()
    call("cuInit", 0)
    call("cuDeviceGet", c.byref(device), 0)
    name = c.create_string_buffer(256)
    call("cuDeviceGetName", name, len(name), device)
    call("cuDevicePrimaryCtxRetain", c.byref(context), device)
    try:
        call("cuCtxSetCurrent", context)
        call("cuMemAlloc_v2", c.byref(memory), 4)
        value = c.c_uint32(41)
        call("cuMemcpyHtoD_v2", memory, c.byref(value), 4)
        ptx = c.create_string_buffer(PTX)
        call("cuModuleLoadData", c.byref(module), ptx)
        call("cuModuleGetFunction", c.byref(function), module, b"add_one")
        parameters = (c.c_void_p * 1)(c.addressof(memory))
        call("cuLaunchKernel", function, 1, 1, 1, 1, 1, 1, 0, None, parameters, None)
        call("cuCtxSynchronize")
        call("cuMemcpyDtoH_v2", c.byref(value), memory, 4)
        if value.value != 42:
            raise RuntimeError("GPU kernel returned an incorrect result")
        return {
            "device": name.value.decode("utf-8"),
            "input": 41,
            "result": value.value,
        }
    finally:
        # Context release also reclaims resources if a failed CUDA operation
        # prevents individual cleanup; no physical GPU reset is requested.
        if module.value:
            cuda.cuModuleUnload(module)
        if memory.value:
            cuda.cuMemFree_v2(memory)
        cuda.cuCtxSetCurrent(None)
        cuda.cuDevicePrimaryCtxRelease_v2(device)


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
