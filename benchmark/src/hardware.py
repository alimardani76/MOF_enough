"""Conservative CPU and memory packing for the verified receiving profile."""
import os
import psutil

def native_core_masks():
    """Enumerate Windows processor-group masks for actual physical cores."""
    if os.name!="nt":
        return {}
    import ctypes
    from ctypes import wintypes
    import struct
    kernel=ctypes.WinDLL("kernel32",use_last_error=True)
    get=kernel.GetLogicalProcessorInformationEx
    get.argtypes=(ctypes.c_int,ctypes.c_void_p,ctypes.POINTER(wintypes.DWORD))
    get.restype=wintypes.BOOL
    size=wintypes.DWORD()
    get(0,None,ctypes.byref(size))
    if not size.value:
        return {}
    buf=ctypes.create_string_buffer(size.value)
    if not get(0,buf,ctypes.byref(size)):
        return {}
    positions={}
    offset=0
    data=buf.raw
    mask_fmt="<Q" if ctypes.sizeof(ctypes.c_void_p)==8 else "<I"
    mask_len=struct.calcsize(mask_fmt)
    while offset<size.value:
        relationship,record_len=struct.unpack_from("<II",data,offset)
        if record_len<32+mask_len+8 or relationship!=0 or offset+record_len>size.value:
            return {}
        mask=struct.unpack_from(mask_fmt,data,offset+32)[0]
        group=struct.unpack_from("<H",data,offset+32+mask_len)[0]
        positions.setdefault(group,[]).append(mask)
        offset+=record_len
    return positions

def detected():
    process=psutil.Process()
    logical=total=psutil.cpu_count() or 1
    affinity=None
    try:
        affinity=process.cpu_affinity()
        logical=min(logical,len(affinity))
    except (AttributeError,NotImplementedError,psutil.Error):
        pass
    if hasattr(os,"process_cpu_count"):
        logical=min(logical,os.process_cpu_count() or logical)
    groups=native_core_masks()
    physical=min(logical,psutil.cpu_count(logical=False) or logical)
    authority="system physical count capped by affinity"
    if affinity is not None and len(groups)==1:
        available_mask=sum(1<<int(i) for i in set(affinity))
        found=sum(bool(mask&available_mask) for mask in next(iter(groups.values())))
        if found:
            physical=min(logical,found)
            authority="Windows physical core masks intersected with process affinity"
    return dict(logical=logical,physical=physical,system_logical=total,thread_budget=max(1,logical-1),
                physical_source=authority,total_ram_bytes=psutil.virtual_memory().total)

def allocation(template,hardware,override=None):
    cap=min(hardware["physical"],hardware["thread_budget"])
    if override is not None and (len(override)!=2 or not all(1<=n<=cap for n in override)):
        raise ValueError(f"RF and LightGBM thread allocations must be within 1..{cap}")
    requested=override or (template["threads"]["rf"],template["threads"]["lgbm"])
    budget=hardware["thread_budget"]
    if override is None and 6<=budget<sum(requested) and hardware.get("total_ram_bytes",0)>=16*2**30:
        requested=tuple(min(t,budget//2) for t in requested)
    return dict(rf=min(cap,requested[0]),lgbm=min(cap,requested[1]),ridge=1)

def compatible_host(bound_hardware,live):
    return live["logical"]>=bound_hardware["logical"] and live["physical"]>=bound_hardware["physical"]

def pack_pair(first,second,profile,proof,available):
    """Only pair the measured descriptor workload, and reserve headroom for both workers."""
    jobs=(first,second)
    if any(j["experiment"]!="A" or j["family"]!="geo_plus_rac" or j["model"] not in ("rf","lgbm") for j in jobs):
        return False
    if sum(j["threads"] for j in jobs)>profile["hardware"]["thread_budget"]:
        return False
    rows=[proof["jobs"][j["model"]] for j in jobs]
    if any(r.get("threads")!=j["threads"] or not r.get("passed") for r,j in zip(rows,jobs,strict=True)):
        return False
    reserve=profile["reserve_runtime_bytes"]
    # Measured entire-process RSS, with 35% headroom per independent worker.
    need=sum(max(int(r["peak_rss"]*1.35),profile["minimum_start_available_bytes"]-reserve) for r in rows)+reserve
    return available>=need

