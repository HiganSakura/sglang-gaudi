"""The recipe's tensor interface, via ctypes -- enumeration does not allocate."""
import ctypes, sys

RECIPE = sys.argv[1] if len(sys.argv) > 1 else "/home/user/aot_recipes/stage1.recipe"
lib = ctypes.CDLL("/usr/lib/habanalabs/libSynapse.so", use_errno=True)
lib.synInitialize()

handle = ctypes.c_void_p()
rc = lib.synRecipeDeSerialize(ctypes.byref(handle), RECIPE.encode())
print(f"  deserialize -> {rc}")

amount = ctypes.c_uint32()
rc = lib.synTensorRetrieveLaunchAmount(handle, ctypes.byref(amount))
print(f"  launch amount -> {rc} count={amount.value}")

n = amount.value
ids = (ctypes.c_uint64 * n)()
rc = lib.synTensorRetrieveLaunchIds(handle, ids, n)
print(f"  launch ids -> {rc}  first: {list(ids)[:6]}")

#: ``synRetrievedLaunchTensorInfoExt``, field for field from
#: ``dsv4/aot_recipe.py``'s ``_LaunchTensorInfoExt``.
#:
#: **The first version of this struct was written from memory and was wrong**: it
#: used ``c_char_p`` for the name instead of a fixed array, and omitted
#: ``tensorMinSize``, ``tensorPermutation`` and ``reserved``. Everything after
#: ``tensorMaxSize`` was therefore shifted, and the loop that reads the fields
#: segfaulted with no output at all -- which reads as "the call failed" when the
#: call had in fact returned ``synSuccess`` on 38 tensors.
_HABANA_DIM_MAX = 25
_NAME_MAX = 1024


class Info(ctypes.Structure):
    _fields_ = [
        ("tensorName", ctypes.c_char * _NAME_MAX),
        ("tensorId", ctypes.c_uint64),
        ("tensorType", ctypes.c_int),
        ("tensorDataType", ctypes.c_int),
        ("tensorDims", ctypes.c_uint32),
        ("tensorMaxSize", ctypes.c_uint64 * _HABANA_DIM_MAX),
        ("tensorMinSize", ctypes.c_uint64 * _HABANA_DIM_MAX),
        ("tensorPermutation", ctypes.c_uint8 * _HABANA_DIM_MAX),
        ("tensorSectionId", ctypes.c_uint32),
        ("tensorOffsetInSection", ctypes.c_uint64),
        ("isInput", ctypes.c_uint8),
        ("reserved", ctypes.c_uint32 * 10),
    ]

infos = (Info * n)()
for i in range(n):
    infos[i].tensorId = ids[i]
rc = lib.synTensorRetrieveLaunchInfoByIdExt(handle, n, infos)
print(f"  launch info Ext -> {rc}")
secs = {}
for i in range(n):
    t = infos[i]
    secs.setdefault(t.tensorSectionId, 0)
    secs[t.tensorSectionId] = max(secs[t.tensorSectionId], t.tensorOffsetInSection)
for i in range(min(5, n)):
    t = infos[i]
    dims = list(t.tensorMaxSize)[: t.tensorDims]
    print(f"    {t.tensorName.decode() if t.tensorName else '?':<24} sec={t.tensorSectionId} "
          f"off={t.tensorOffsetInSection} dims={dims} dt={t.tensorDataType} in={t.isInput}")
print(f"  sections seen: {sorted(secs.items())[:10]}")
