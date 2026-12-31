//! C ABI used by the C++ PyTorch backend (csrc/) to reach the Rust runtime.
//!
//! Every function returns 0 on success; on failure it returns -1 and the
//! message is available from `vkt_last_error` on the same thread.

use std::cell::RefCell;
use std::ffi::{c_char, c_void, CStr, CString};

use vkcore::{Allocation, Declared, Placement};

use crate::{current_device, runtime, started};

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn fail(message: impl std::fmt::Display) -> i32 {
    let text = CString::new(message.to_string().replace('\0', " ")).unwrap_or_default();
    LAST_ERROR.with(|e| *e.borrow_mut() = text);
    -1
}

fn status<T, E: std::fmt::Display>(r: Result<T, E>) -> i32 {
    match r {
        Ok(_) => 0,
        Err(e) => fail(e),
    }
}

/// An allocation as seen from C++.
#[repr(C)]
pub struct VktAlloc {
    /// Opaque handle to pass back to `vkt_free`.
    pub handle: *mut c_void,
    /// Host pointer to the first byte: mapped memory, or for unmapped
    /// memory a key that must not be dereferenced (`vkt_read`, `vkt_write`).
    pub host: *mut u8,
    /// GPU address of the first byte.
    pub address: u64,
    pub size: u64,
    /// 1 if the host maps the memory, 0 if not.
    pub mapped: i32,
    /// The device ("vk:i") whose memory it is.
    pub device: u32,
}

/// What `VktAlloc::handle` points to.
struct Handle {
    device: usize,
    alloc: Allocation,
}

unsafe fn give(a: Allocation, out: *mut VktAlloc) {
    let device = current_device();
    *out = VktAlloc {
        handle: Box::into_raw(Box::new(Handle { device, alloc: a })) as *mut c_void,
        host: a.host_ptr(),
        address: a.address,
        size: a.size,
        mapped: a.mapped as i32,
        device: device as u32,
    };
}

#[no_mangle]
pub extern "C" fn vkt_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn vkt_alloc(nbytes: u64, out: *mut VktAlloc) -> i32 {
    let rt = match runtime() {
        Ok(rt) => rt,
        Err(e) => return fail(e),
    };
    match rt.alloc(nbytes) {
        Ok(a) => {
            give(a, out);
            0
        }
        Err(e) => fail(e),
    }
}

/// `vkt_alloc` in host memory, which the host maps wherever the GPU's
/// memory is full: for words it reads after every synchronization (the
/// device's error word).
#[no_mangle]
pub unsafe extern "C" fn vkt_alloc_host(nbytes: u64, out: *mut VktAlloc) -> i32 {
    let rt = match runtime() {
        Ok(rt) => rt,
        Err(e) => return fail(e),
    };
    match rt.alloc_in(nbytes, Placement::Host) {
        Ok(a) => {
            give(a, out);
            0
        }
        Err(e) => fail(e),
    }
}

/// Copies `n` bytes of device memory at GPU address `address` to `dst`,
/// after the queued work.
#[no_mangle]
pub unsafe extern "C" fn vkt_read(address: u64, dst: *mut u8, n: u64) -> i32 {
    match runtime() {
        Ok(rt) => status(rt.read(address, std::slice::from_raw_parts_mut(dst, n as usize))),
        Err(e) => fail(e),
    }
}

/// Copies `n` bytes from `src` to device memory at GPU address `address`,
/// after the queued work.
#[no_mangle]
pub unsafe extern "C" fn vkt_write(address: u64, src: *const u8, n: u64) -> i32 {
    match runtime() {
        Ok(rt) => status(rt.write(address, std::slice::from_raw_parts(src, n as usize))),
        Err(e) => fail(e),
    }
}

/// Queues a copy of `n` bytes of device memory from GPU address `src` to `dst`.
#[no_mangle]
pub extern "C" fn vkt_copy(dst: u64, src: u64, n: u64) -> i32 {
    match runtime() {
        Ok(rt) => status(rt.copy(dst, src, n)),
        Err(e) => fail(e),
    }
}

/// Returns an allocation to its device's pool (stream-ordered). Safe after
/// shutdown.
#[no_mangle]
pub unsafe extern "C" fn vkt_free(handle: *mut c_void) {
    if handle.is_null() {
        return;
    }
    let h = *Box::from_raw(handle as *mut Handle);
    if let Some(rt) = started(h.device) {
        rt.free(h.alloc);
    }
}

/// Waits for the current device's queued work.
#[no_mangle]
pub extern "C" fn vkt_synchronize() -> i32 {
    match started(current_device()) {
        Some(rt) => status(rt.synchronize()),
        None => 0,
    }
}

/// How many devices "vk" has (TORCH_VK_DEVICE).
#[no_mangle]
pub extern "C" fn vkt_device_count() -> u32 {
    crate::device_count() as u32
}

/// This thread's current device.
#[no_mangle]
pub extern "C" fn vkt_current_device() -> u32 {
    current_device() as u32
}

/// Makes `device` this thread's current device (-1 if there is none).
#[no_mangle]
pub extern "C" fn vkt_set_device(device: u32) -> i32 {
    status(crate::set_current_device(device as usize))
}

/// Releases cached, unused pool blocks back to the driver (after the queued
/// work finishes), as torch.vk.empty_cache does.
#[no_mangle]
pub extern "C" fn vkt_empty_cache() -> i32 {
    match started(current_device()) {
        Some(rt) => {
            let r = rt.synchronize();
            rt.pool.lock().unwrap().trim();
            status(r)
        }
        None => 0,
    }
}

/// The pool's allocated and reserved bytes, and the peak of the allocated
/// bytes (0 before the runtime starts).
#[no_mangle]
pub unsafe extern "C" fn vkt_memory_stats(allocated: *mut u64, reserved: *mut u64, peak: *mut u64) {
    let (a, r, p) = match started(current_device()).as_ref() {
        Some(rt) => {
            let s = rt.pool.lock().unwrap().stats();
            (s.allocated, s.reserved, s.peak)
        }
        None => (0, 0, 0),
    };
    *allocated = a;
    *reserved = r;
    *peak = p;
}

/// Restarts the peak of the allocated bytes from the bytes allocated now.
#[no_mangle]
pub extern "C" fn vkt_reset_memory_peak() {
    if let Some(rt) = started(current_device()) {
        rt.pool.lock().unwrap().reset_peak();
    }
}

/// Queues kernel `name` specialized with `spec[..nspec]`, with `push[..npush]`
/// as push constants, over a gx x gy x gz grid of workgroups. The stream
/// orders it after the commands that touched the allocations its push
/// constants address (`vkcore::declare`).
#[no_mangle]
pub unsafe extern "C" fn vkt_dispatch(
    name: *const c_char,
    spec: *const u32,
    nspec: usize,
    push: *const u8,
    npush: usize,
    gx: u32,
    gy: u32,
    gz: u32,
) -> i32 {
    vkt_dispatch_declared(name, spec, nspec, push, npush, gx, gy, gz, std::ptr::null(), 0)
}

/// `vkt_dispatch` with `ranges[..nranges]`: for those addresses in the push
/// constants, the exact ranges the kernel reads or writes through them.
#[no_mangle]
pub unsafe extern "C" fn vkt_dispatch_declared(
    name: *const c_char,
    spec: *const u32,
    nspec: usize,
    push: *const u8,
    npush: usize,
    gx: u32,
    gy: u32,
    gz: u32,
    ranges: *const Declared,
    nranges: usize,
) -> i32 {
    let rt = match runtime() {
        Ok(rt) => rt,
        Err(e) => return fail(e),
    };
    let Ok(name) = CStr::from_ptr(name).to_str() else { return fail("kernel name is not UTF-8") };
    let spec = if nspec == 0 { &[][..] } else { std::slice::from_raw_parts(spec, nspec) };
    let push = std::slice::from_raw_parts(push, npush);
    let ranges = if nranges == 0 { &[][..] } else { std::slice::from_raw_parts(ranges, nranges) };
    let queued = rt.dispatch_declared(name, spec, push, [gx, gy, gz], ranges);
    if queued.is_ok() && trace() {
        // Each kernel runs to completion before the next is queued, so a
        // kernel that crashes the driver is the last one printed.
        eprintln!("[torch_vulkan] {name} {spec:?} grid {gx}x{gy}x{gz}");
        return status(rt.synchronize());
    }
    status(queued)
}

/// `TORCH_VK_TRACE=1`: print every kernel launch and wait for it to finish.
fn trace() -> bool {
    static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TRACE.get_or_init(|| std::env::var("TORCH_VK_TRACE").is_ok_and(|v| !v.is_empty() && v != "0"))
}

/// Workgroups and grid stride for a grid-stride kernel over `n` elements.
#[no_mangle]
pub unsafe extern "C" fn vkt_grid_1d(n: u64, groups: *mut u32, stride: *mut u32) -> i32 {
    match runtime() {
        Ok(rt) => {
            let (g, s) = rt.grid_1d(n, 64);
            *groups = g;
            *stride = s;
            0
        }
        Err(e) => fail(e),
    }
}

/// 1 if the device supports float64 shader arithmetic.
#[no_mangle]
pub extern "C" fn vkt_has_float64() -> i32 {
    runtime().map(|rt| rt.ctx.caps.shader_float64 as i32).unwrap_or(0)
}

/// The device's PCI vendor ID (0 without a device).
#[no_mangle]
pub extern "C" fn vkt_vendor_id() -> u32 {
    runtime().map(|rt| rt.ctx.vendor_id).unwrap_or(0)
}

/// The device's SMs or compute units (vkcore `Capabilities::compute_units`),
/// 0 where unknown.
#[no_mangle]
pub extern "C" fn vkt_compute_units() -> u32 {
    runtime().map(|rt| rt.ctx.caps.compute_units).unwrap_or(0)
}

/// The subgroup size kernel `name` runs with (vkcore's SUBGROUP_KERNELS,
/// e.g. "gemmsg_f32"): 0 for other kernels, and where the device cannot run it.
///
/// # Safety
///
/// `name` must be a valid NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn vkt_kernel_subgroup_size(name: *const c_char) -> u32 {
    let Ok(rt) = runtime() else { return 0 };
    let Ok(name) = CStr::from_ptr(name).to_str() else { return 0 };
    vkcore::kernel_subgroup_size(&rt.ctx.caps, name)
}

/// Optional device features as bits (csrc/vk.h `Feature`): 1 float64,
/// 2 int16 (with 16-bit storage), 4 float16 (with 16-bit storage), 8 int8
/// (with 8-bit storage), 16 float16 and 32 bfloat16 cooperative matrices
/// (gemmcm.slang), 64 at least 32 KiB of shared memory per workgroup
/// (fft_reg.slang), 128 an integrated GPU, 256 shaderInt64, 512 float16
/// widened by the GPU's conversion (docs/log/M173), 1024 float16 narrowed by
/// it (M174).
#[no_mangle]
pub extern "C" fn vkt_capabilities() -> u32 {
    let Ok(rt) = runtime() else { return 0 };
    let c = rt.ctx.caps;
    (c.shader_float64 as u32)
        | (((c.shader_int16 && c.storage_buffer_16bit) as u32) << 1)
        | (((c.shader_float16 && c.storage_buffer_16bit) as u32) << 2)
        | (((c.shader_int8 && c.storage_buffer_8bit) as u32) << 3)
        | ((c.cooperative_matrix_f16 as u32) << 4)
        | ((c.cooperative_matrix_bf16 as u32) << 5)
        | (((c.max_shared_memory >= 32 * 1024) as u32) << 6)
        | ((rt.ctx.integrated as u32) << 7)
        | ((c.shader_int64 as u32) << 8)
        | ((c.f16_widen_hw as u32) << 9)
        | (((c.f16_narrow_rte != 0) as u32) << 10)
        | (((c.max_shared_memory >= 38912) as u32) << 11)
}
