//! `torch_vulkan._native`: the extension module behind device "vk".
//!
//! It links the Rust runtime (memory pool, kernels, stream) with the C++
//! PyTorch backend in `csrc/` (allocator, device guard, hooks, aten kernels)
//! through the C ABI in `ffi.rs`. Importing it registers the backend.

mod ffi;

use std::cell::Cell;
use std::sync::{Arc, Mutex, OnceLock};

use pyo3::exceptions::{PyIndexError, PyRuntimeError};
use pyo3::prelude::*;
use vkcore::Runtime;

/// The runtime of each device "vk:i" (docs/log/M150), created on first use.
pub(crate) static RUNTIMES: Mutex<Vec<Option<Arc<Runtime>>>> = Mutex::new(Vec::new());

thread_local! {
    /// This thread's current device (the device guard's; csrc/backend.cpp).
    static CURRENT: Cell<usize> = const { Cell::new(0) };
}

/// How many devices "vk" has: the entries of `TORCH_VK_DEVICE` (1 unset).
pub(crate) fn device_count() -> usize {
    static COUNT: OnceLock<usize> = OnceLock::new();
    *COUNT.get_or_init(vkcore::visible_device_count)
}

pub(crate) fn current_device() -> usize {
    CURRENT.with(Cell::get)
}

/// Makes `device` this thread's current device.
pub(crate) fn set_current_device(device: usize) -> Result<(), String> {
    if device >= device_count() {
        return Err(no_such_device(device));
    }
    CURRENT.with(|c| c.set(device));
    Ok(())
}

fn no_such_device(device: usize) -> String {
    let n = device_count();
    format!(
        "vk:{device} does not exist: there {} {n} device{} (TORCH_VK_DEVICE lists the devices, as in TORCH_VK_DEVICE=0,1)",
        if n == 1 { "is" } else { "are" },
        if n == 1 { "" } else { "s" }
    )
}

/// The runtime of device `device`, created on first use.
pub(crate) fn runtime_on(device: usize) -> Result<Arc<Runtime>, String> {
    if device >= device_count() {
        return Err(no_such_device(device));
    }
    let mut slots = RUNTIMES.lock().unwrap();
    if slots.len() <= device {
        slots.resize(device + 1, None);
    }
    if slots[device].is_none() {
        slots[device] = Some(Arc::new(Runtime::new_on(device).map_err(|e| e.to_string())?));
    }
    Ok(slots[device].as_ref().unwrap().clone())
}

/// The runtime of this thread's current device, created on first use.
pub(crate) fn runtime() -> Result<Arc<Runtime>, String> {
    runtime_on(current_device())
}

/// The runtime of `device` if it has started.
pub(crate) fn started(device: usize) -> Option<Arc<Runtime>> {
    RUNTIMES.lock().unwrap().get(device).cloned().flatten()
}

fn py_runtime() -> PyResult<Arc<Runtime>> {
    runtime().map_err(PyRuntimeError::new_err)
}

extern "C" {
    fn vkt_register_backend();
    fn vkt_clear_fft_caches();
    fn vkt_release_device_error_word();
    fn vkt_take_device_error() -> i32;
    fn vkt_read_log_mark(name: *const std::ffi::c_char);
    fn vkt_record_fallback(op: *const std::ffi::c_char) -> i32;
    fn vkt_cpu_fallback_enabled() -> i32;
    fn vkt_set_cpu_fallback(on: i32);
    fn vkt_manual_seed(seed: u64);
    fn vkt_initial_seed() -> u64;
    fn vkt_seed() -> u64;
    fn vkt_get_rng_state(seed: *mut u64, offset: *mut u64);
    fn vkt_set_rng_state(seed: u64, offset: u64);
    fn vkt_fallback_counts(buf: *mut std::ffi::c_char, len: usize) -> usize;
    fn vkt_exact_float32_products(enter: i32);
    fn vkt_set_fp16_arithmetic(enabled: i32);
    fn vkt_fp16_arithmetic() -> i32;
    fn vkt_prepare_capture();
    fn vkt_locate(data: *const std::ffi::c_void, address: *mut u64, device: *mut i32) -> i32;
}

/// The 8-byte word at host address `ptr`, which must be 8-byte aligned.
fn word(ptr: usize) -> PyResult<&'static std::sync::atomic::AtomicU64> {
    if ptr == 0 || !ptr.is_multiple_of(8) {
        return Err(PyRuntimeError::new_err("torch_vulkan: an atomic word needs an 8-byte aligned address"));
    }
    Ok(unsafe { &*(ptr as *const std::sync::atomic::AtomicU64) })
}

/// Stores `value` in the word at `ptr` (shared memory) with release
/// ordering: every write this thread made before it is visible to a thread
/// whose acquire load sees `value` (the vk process group's shared-memory
/// flags: docs/log/M259).
#[pyfunction]
fn shm_store_release(ptr: usize, value: u64) -> PyResult<()> {
    word(ptr)?.store(value, std::sync::atomic::Ordering::Release);
    Ok(())
}

/// Waits until the word at `ptr` is at least `value`, loading it with
/// acquire ordering: polled, then with sleeps growing to 100 us. False if
/// `timeout_s` seconds pass first (a peer that died or is stuck).
#[pyfunction]
fn shm_wait_acquire(py: Python<'_>, ptr: usize, value: u64, timeout_s: f64) -> PyResult<bool> {
    let w = word(ptr)?;
    let limit = std::time::Duration::from_secs_f64(timeout_s.max(0.0));
    Ok(py.detach(|| {
        let start = std::time::Instant::now();
        let mut pause = std::time::Duration::from_micros(1);
        let mut spins = 0u32;
        loop {
            if w.load(std::sync::atomic::Ordering::Acquire) >= value {
                return true;
            }
            if start.elapsed() >= limit {
                return false;
            }
            if spins < 256 {
                spins += 1;
                std::hint::spin_loop();
            } else {
                std::thread::sleep(pause);
                pause = (pause * 2).min(std::time::Duration::from_micros(100));
            }
        }
    }))
}

/// The GPU address and runtime of vk data pointer `data`.
fn locate(data: usize) -> PyResult<(u64, Arc<Runtime>)> {
    let (mut address, mut device) = (0u64, 0i32);
    if unsafe { vkt_locate(data as *const std::ffi::c_void, &mut address, &mut device) } != 0 {
        return Err(PyRuntimeError::new_err("torch_vulkan: not a vk data pointer"));
    }
    Ok((address, runtime_on(device as usize).map_err(PyRuntimeError::new_err)?))
}

/// Submits the work queued so far on the device holding vk data pointer
/// `data`; returns the timeline value that signals its end (the vk process
/// group: docs/log/M258).
#[pyfunction]
fn flush_for(py: Python<'_>, data: usize) -> PyResult<u64> {
    let (_, rt) = locate(data)?;
    py.detach(|| rt.flush().map_err(|e| e.to_string())).map_err(PyRuntimeError::new_err)
}

/// Copies `n` bytes from vk data pointer `src` to host address `dst` once
/// the batch with timeline value `value` has finished, not waiting for the
/// work queued since where the memory is mapped (vkcore's
/// `Runtime::read_after`). The caller vouches that nothing queued after
/// `value` writes those bytes.
#[pyfunction]
fn read_after(py: Python<'_>, src: usize, dst: usize, n: usize, value: u64) -> PyResult<()> {
    let (address, rt) = locate(src)?;
    py.detach(|| rt.read_after(address, unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, n) }, value).map_err(|e| e.to_string())).map_err(PyRuntimeError::new_err)
}

/// Copies `n` bytes from host address `src` to vk data pointer `dst` once
/// the batch with timeline value `value` has finished (vkcore's
/// `Runtime::write_after`). The caller vouches that nothing queued after
/// `value` uses those bytes.
#[pyfunction]
fn write_after(py: Python<'_>, dst: usize, src: usize, n: usize, value: u64) -> PyResult<()> {
    let (address, rt) = locate(dst)?;
    py.detach(|| rt.write_after(address, unsafe { std::slice::from_raw_parts(src as *const u8, n) }, value).map_err(|e| e.to_string())).map_err(PyRuntimeError::new_err)
}

/// The operation codes the kernels take (`crates/vkcore/shaders/opcodes.txt`),
/// as {"FAMILY_NAME": code}: torch.compile's backend "vk" writes them into
/// shaders/fused.slang's programs (python/torch_vulkan/_fusion.py).
#[pyfunction]
fn opcodes() -> std::collections::HashMap<String, u32> {
    include_str!("../../vkcore/shaders/opcodes.txt")
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| {
            let parts: Vec<&str> = l.split_whitespace().collect();
            (format!("{}_{}", parts[0], parts[1]), parts[2].parse().expect("opcodes.txt: code must be a number"))
        })
        .collect()
}

/// Waits until all queued GPU work of the current device has finished;
/// raises IndexError if a kernel met an out-of-range index since the last
/// check.
#[pyfunction]
fn synchronize() -> PyResult<()> {
    py_runtime()?.synchronize().map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    if unsafe { vkt_take_device_error() } != 0 {
        return Err(PyIndexError::new_err("torch_vulkan: index out of range in an earlier indexing kernel"));
    }
    Ok(())
}

/// How many devices "vk" has (TORCH_VK_DEVICE's entries; 1 unset).
#[pyfunction(name = "device_count")]
fn py_device_count() -> usize {
    device_count()
}

/// This thread's current device.
#[pyfunction(name = "current_device")]
fn py_current_device() -> usize {
    current_device()
}

/// Makes `device` this thread's current device.
#[pyfunction(name = "set_device")]
fn py_set_device(device: usize) -> PyResult<()> {
    set_current_device(device).map_err(PyRuntimeError::new_err)
}

/// The devices whose runtime has started.
#[pyfunction]
fn started_devices() -> Vec<usize> {
    RUNTIMES.lock().unwrap().iter().enumerate().filter(|(_, r)| r.is_some()).map(|(i, _)| i).collect()
}

/// Counts (and warns about, once) an op that ran on the CPU; false with the
/// CPU fallback off, where the caller must raise instead.
#[pyfunction]
fn record_fallback(op: &str) -> bool {
    let name = std::ffi::CString::new(op.replace('\0', " ")).unwrap_or_default();
    unsafe { vkt_record_fallback(name.as_ptr()) == 0 }
}

/// Whether ops without a Vulkan kernel may run on the CPU (off by default).
#[pyfunction]
fn cpu_fallback_enabled() -> bool {
    unsafe { vkt_cpu_fallback_enabled() != 0 }
}

/// Turns the CPU fallback on or off for the process.
#[pyfunction]
fn set_cpu_fallback(on: bool) {
    unsafe { vkt_set_cpu_fallback(i32::from(on)) }
}

/// The stream's counts since start-up, as (name, count) pairs: commands
/// recorded, barriers put between them, and commands recorded without a
/// declaration of the memory they touch (docs/log/M37).
#[pyfunction]
fn barrier_stats() -> PyResult<Vec<(&'static str, u64)>> {
    let s = py_runtime()?.barrier_stats();
    Ok(vec![("commands", s.commands), ("barriers", s.barriers), ("undeclared", s.undeclared)])
}

/// The stream's back-pressure so far, as (name, value) pairs (docs/log/M59):
/// batches submitted, waits before a submission and their total time (s),
/// kernels timed with timestamp queries, the most estimated GPU time queued
/// after a submission (s), the most submissions in flight, the estimated GPU
/// time queued now (s), cost classes seen, and the bounds in force (0: none):
/// estimated time queued (s), submissions in flight, measure-first (0 or 1).
#[pyfunction]
fn queue_stats() -> PyResult<Vec<(&'static str, f64)>> {
    let rt = py_runtime()?;
    let s = rt.stream.lock().unwrap();
    let q = s.queue_stats();
    Ok(vec![
        ("submissions", q.submissions as f64),
        ("waits", q.waits as f64),
        ("wait_s", q.wait_ns as f64 * 1e-9),
        ("timed", q.timed as f64),
        ("max_queued_s", q.max_queued_ns * 1e-9),
        ("max_in_flight", q.max_in_flight as f64),
        ("queued_s", s.queued_ns() * 1e-9),
        ("cost_classes", s.pacing.costs.len() as f64),
        ("limit_queued_s", s.pacing.max_queued_ns as f64 * 1e-9),
        ("limit_in_flight", s.max_in_flight as f64),
        ("measure_first", s.pacing.measure_first as u8 as f64),
    ])
}

/// The stream's barrier mode: "tracked", "check", "every" or "full"
/// (TORCH_VK_BARRIERS; docs/log/M37).
#[pyfunction]
fn barrier_mode() -> PyResult<&'static str> {
    use vkcore::BarrierMode::*;
    Ok(match py_runtime()?.stream.lock().unwrap().mode() {
        Tracked => "tracked",
        Check => "check",
        Every => "every",
        Full => "full",
    })
}

/// Switches the stream's barrier mode (for tests: A/B runs in one process).
/// "check" applies to declared dispatches only through TORCH_VK_BARRIERS.
#[pyfunction]
fn set_barrier_mode(mode: &str) -> PyResult<()> {
    use vkcore::BarrierMode::*;
    let mode = match mode {
        "tracked" => Tracked,
        "check" => Check,
        "every" => Every,
        "full" => Full,
        _ => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown barrier mode {mode:?}"))),
    };
    py_runtime()?.stream.lock().unwrap().set_mode(mode);
    Ok(())
}

/// TORCH_VK_READ_LOG: starts a new section, `name`, of this process's log of
/// host reads (docs/log/M37).
#[pyfunction]
fn read_log_mark(name: &str) {
    let name = std::ffi::CString::new(name.replace(['\0', '\n'], " ")).unwrap_or_default();
    unsafe { vkt_read_log_mark(name.as_ptr()) }
}

/// Optional device features as bits (1 float64, 2 int16, 4 float16, 8 int8).
#[pyfunction]
fn capabilities() -> u32 {
    ffi::vkt_capabilities()
}

/// The device's SMs or compute units (0 where unknown), which matrix
/// products choose their tiles and split k by.
#[pyfunction]
fn compute_units() -> u32 {
    ffi::vkt_compute_units()
}

/// The subgroup size kernel `name` runs with (e.g. "gemmsg_f32"): 0 for
/// kernels not written for subgroups and where the device cannot run it.
#[pyfunction]
fn kernel_subgroup_size(name: &str) -> u32 {
    runtime().map(|rt| vkcore::kernel_subgroup_size(&rt.ctx.caps, name)).unwrap_or(0)
}

/// Enters (true) or leaves (false) a scope of this thread in which float32
/// matrix products stay in float32 whatever torch.set_float32_matmul_precision
/// says (csrc/linalg.cpp); for ops written as products, such as pooling and
/// interpolation.
#[pyfunction]
fn exact_float32_products(enter: bool) {
    unsafe { vkt_exact_float32_products(enter as i32) }
}

/// Seeds the default random generator (offset back to 0).
#[pyfunction]
fn manual_seed(seed: u64) {
    unsafe { vkt_manual_seed(seed) }
}

/// The default generator's seed.
#[pyfunction]
fn initial_seed() -> u64 {
    unsafe { vkt_initial_seed() }
}

/// Seeds the default generator nondeterministically; returns the seed.
#[pyfunction]
fn seed() -> u64 {
    unsafe { vkt_seed() }
}

/// (seed, offset) of the default generator.
#[pyfunction]
fn get_rng_state() -> (u64, u64) {
    let (mut s, mut o) = (0u64, 0u64);
    unsafe { vkt_get_rng_state(&mut s, &mut o) };
    (s, o)
}

#[pyfunction]
fn set_rng_state(seed: u64, offset: u64) {
    unsafe { vkt_set_rng_state(seed, offset) }
}

/// Lets float16 matrix products and convolutions multiply and add in float16.
#[pyfunction]
fn set_fp16_arithmetic(enabled: bool) {
    unsafe { vkt_set_fp16_arithmetic(i32::from(enabled)) }
}

#[pyfunction]
fn get_fp16_arithmetic() -> bool {
    unsafe { vkt_fp16_arithmetic() != 0 }
}

#[pyfunction]
fn device_name() -> PyResult<String> {
    Ok(py_runtime()?.ctx.device_name.clone())
}

/// The current device's PCI vendor ID (0x1002 AMD, 0x10DE NVIDIA, 0x8086
/// Intel, ...).
#[pyfunction]
fn vendor_id() -> PyResult<u32> {
    Ok(py_runtime()?.ctx.vendor_id)
}

/// Every Vulkan device the loader finds, as (name, kind) in its order,
/// without starting torch-vulkan's device (`TORCH_VK_DEVICE` counts in it).
#[pyfunction]
fn physical_devices() -> PyResult<Vec<(String, String)>> {
    vkcore::physical_devices()
        .map(|list| list.into_iter().map(|d| (d.name, d.kind.to_string())).collect())
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Kernels dispatched so far (for profiling: launches per op).
#[pyfunction]
fn dispatch_count() -> PyResult<u64> {
    Ok(py_runtime()?.stream.lock().unwrap().dispatches)
}

/// Names of all compiled kernels.
#[pyfunction]
fn kernels() -> Vec<&'static str> {
    vkcore::KernelCache::names().collect()
}

/// (allocated bytes, reserved bytes, blocks, reserved bytes in unmapped
/// memory) of the memory pool.
#[pyfunction]
fn memory_stats() -> PyResult<(u64, u64, usize, u64)> {
    let s = py_runtime()?.pool.lock().unwrap().stats();
    Ok((s.allocated, s.reserved, s.blocks, s.unmapped))
}

/// Releases cached, unused pool blocks back to the driver.
#[pyfunction]
fn empty_cache() -> PyResult<()> {
    let rt = py_runtime()?;
    rt.synchronize().map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    rt.pool.lock().unwrap().trim();
    Ok(())
}

/// Validation-layer warnings/errors so far (needs TORCH_VK_VALIDATE=1).
#[pyfunction]
fn validation_issues() -> usize {
    vkcore::validation_issues()
}

/// The most recent validation-layer message ("" if none yet).
#[pyfunction]
fn last_validation_message() -> String {
    vkcore::last_validation_message()
}

/// {op: count} of aten ops that ran on the CPU instead of the GPU.
#[pyfunction]
fn fallback_counts() -> Vec<(String, u64)> {
    let len = unsafe { vkt_fallback_counts(std::ptr::null_mut(), 0) };
    let mut buf = vec![0u8; len + 64];
    unsafe { vkt_fallback_counts(buf.as_mut_ptr() as *mut std::ffi::c_char, buf.len()) };
    let text = String::from_utf8_lossy(&buf[..buf.iter().position(|&b| b == 0).unwrap_or(0)]).into_owned();
    text.lines()
        .filter_map(|l| l.rsplit_once('='))
        .filter_map(|(op, n)| n.parse().ok().map(|n| (op.to_owned(), n)))
        .collect()
}

fn rt_err(e: Box<dyn std::error::Error>) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

/// Starts capturing a graph (torch_vulkan.VkGraph; docs/log/M80): queued
/// work is submitted, then commands are recorded for the graph instead of
/// run. Returns the graph's id.
#[pyfunction]
fn graph_begin_capture() -> PyResult<u64> {
    let rt = py_runtime()?;
    // (lazily created device state that a capture could not create: it
    // synchronizes)
    unsafe { vkt_prepare_capture() };
    rt.synchronize().map_err(rt_err)?;
    rt.begin_capture().map_err(rt_err)
}

/// Ends the capture in progress; returns its graph's id.
#[pyfunction]
fn graph_end_capture() -> PyResult<u64> {
    py_runtime()?.end_capture().map_err(rt_err)
}

/// Abandons the capture in progress, if any.
#[pyfunction]
fn graph_abort_capture() -> PyResult<()> {
    py_runtime()?.abort_capture();
    Ok(())
}

/// The id of the graph being captured, or None.
#[pyfunction]
fn graph_capturing() -> PyResult<Option<u64>> {
    Ok(py_runtime()?.stream.lock().unwrap().capturing())
}

/// Queues graph `id` again.
#[pyfunction]
fn graph_replay(id: u64) -> PyResult<()> {
    py_runtime()?.replay(id).map_err(rt_err)
}

/// Releases graph `id` (its command buffers and pinned memory). A no-op
/// after shutdown.
#[pyfunction]
fn graph_release(id: u64) -> PyResult<()> {
    match started(current_device()) {
        Some(rt) => rt.release_graph(id).map_err(rt_err),
        None => Ok(()),
    }
}

/// (command buffers of graph `id`, bytes of freed graph memory held, pinned
/// allocations) for tests.
#[pyfunction]
fn graph_info(id: u64) -> PyResult<(Option<usize>, u64, usize)> {
    let rt = py_runtime()?;
    let (held, pins) = rt.pool.lock().unwrap().graph_memory();
    let size = rt.stream.lock().unwrap().graph_size(id);
    Ok((size, held, pins))
}

/// Finishes queued work and destroys the runtime (saving the pipeline cache).
#[pyfunction]
fn shutdown() {
    // Cached device tables must be freed while the memory pool still exists.
    unsafe {
        vkt_clear_fft_caches();
        vkt_release_device_error_word();
    }
    let all = std::mem::take(&mut *RUNTIMES.lock().unwrap());
    for rt in all.iter().flatten() {
        let _ = rt.synchronize();
    }
    drop(all);
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    unsafe { vkt_register_backend() };
    m.add_function(wrap_pyfunction!(synchronize, m)?)?;
    m.add_function(wrap_pyfunction!(flush_for, m)?)?;
    m.add_function(wrap_pyfunction!(read_after, m)?)?;
    m.add_function(wrap_pyfunction!(write_after, m)?)?;
    m.add_function(wrap_pyfunction!(shm_store_release, m)?)?;
    m.add_function(wrap_pyfunction!(shm_wait_acquire, m)?)?;
    m.add_function(wrap_pyfunction!(py_device_count, m)?)?;
    m.add_function(wrap_pyfunction!(py_current_device, m)?)?;
    m.add_function(wrap_pyfunction!(py_set_device, m)?)?;
    m.add_function(wrap_pyfunction!(started_devices, m)?)?;
    m.add_function(wrap_pyfunction!(barrier_stats, m)?)?;
    m.add_function(wrap_pyfunction!(queue_stats, m)?)?;
    m.add_function(wrap_pyfunction!(read_log_mark, m)?)?;
    m.add_function(wrap_pyfunction!(barrier_mode, m)?)?;
    m.add_function(wrap_pyfunction!(set_barrier_mode, m)?)?;
    m.add_function(wrap_pyfunction!(device_name, m)?)?;
    m.add_function(wrap_pyfunction!(vendor_id, m)?)?;
    m.add_function(wrap_pyfunction!(physical_devices, m)?)?;
    m.add_function(wrap_pyfunction!(dispatch_count, m)?)?;
    m.add_function(wrap_pyfunction!(record_fallback, m)?)?;
    m.add_function(wrap_pyfunction!(cpu_fallback_enabled, m)?)?;
    m.add_function(wrap_pyfunction!(set_cpu_fallback, m)?)?;
    m.add_function(wrap_pyfunction!(capabilities, m)?)?;
    m.add_function(wrap_pyfunction!(kernel_subgroup_size, m)?)?;
    m.add_function(wrap_pyfunction!(compute_units, m)?)?;
    m.add_function(wrap_pyfunction!(exact_float32_products, m)?)?;
    m.add_function(wrap_pyfunction!(manual_seed, m)?)?;
    m.add_function(wrap_pyfunction!(initial_seed, m)?)?;
    m.add_function(wrap_pyfunction!(seed, m)?)?;
    m.add_function(wrap_pyfunction!(get_rng_state, m)?)?;
    m.add_function(wrap_pyfunction!(set_rng_state, m)?)?;
    m.add_function(wrap_pyfunction!(set_fp16_arithmetic, m)?)?;
    m.add_function(wrap_pyfunction!(get_fp16_arithmetic, m)?)?;
    m.add_function(wrap_pyfunction!(kernels, m)?)?;
    m.add_function(wrap_pyfunction!(memory_stats, m)?)?;
    m.add_function(wrap_pyfunction!(empty_cache, m)?)?;
    m.add_function(wrap_pyfunction!(validation_issues, m)?)?;
    m.add_function(wrap_pyfunction!(last_validation_message, m)?)?;
    m.add_function(wrap_pyfunction!(fallback_counts, m)?)?;
    m.add_function(wrap_pyfunction!(shutdown, m)?)?;
    m.add_function(wrap_pyfunction!(graph_begin_capture, m)?)?;
    m.add_function(wrap_pyfunction!(graph_end_capture, m)?)?;
    m.add_function(wrap_pyfunction!(graph_abort_capture, m)?)?;
    m.add_function(wrap_pyfunction!(graph_capturing, m)?)?;
    m.add_function(wrap_pyfunction!(graph_replay, m)?)?;
    m.add_function(wrap_pyfunction!(graph_release, m)?)?;
    m.add_function(wrap_pyfunction!(graph_info, m)?)?;
    m.add_function(wrap_pyfunction!(opcodes, m)?)?;
    Ok(())
}
