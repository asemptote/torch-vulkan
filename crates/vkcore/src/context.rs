//! Instance, device and queue setup, capability queries, and optional
//! validation-layer reporting.

use std::ffi::{c_void, CStr};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use ash::vk;

use crate::Result;

/// Device features this backend relies on, as reported by the driver.
#[derive(Debug, Clone, Copy)]
pub struct Capabilities {
    pub api_version: u32,
    pub shader_float64: bool,
    pub shader_int64: bool,
    pub shader_int16: bool,
    pub shader_float16: bool,
    pub shader_int8: bool,
    pub buffer_device_address: bool,
    pub scalar_block_layout: bool,
    pub vulkan_memory_model: bool,
    /// Device-scope barriers (factorization kernels order global memory
    /// between a workgroup's threads with them).
    pub vulkan_memory_model_device_scope: bool,
    pub timeline_semaphore: bool,
    pub storage_buffer_16bit: bool,
    pub storage_buffer_8bit: bool,
    /// VK_KHR_shader_float_controls (core in 1.2). SPIR-V 1.3 modules declare
    /// SPV_KHR_float_controls for their denormal modes; without it vkcore
    /// strips the modes, their capability and that extension.
    pub float_controls: bool,
    /// Shaders can keep float32 / float64 denormals (otherwise they may flush to zero).
    pub denorm_preserve_f32: bool,
    pub denorm_preserve_f64: bool,
    /// Shaders can ask for float64 NaN/inf/signed zero to be kept
    /// (SignedZeroInfNanPreserve): Mesa's ANV otherwise lowers 1.0 / NaN to 0.
    pub nan_preserve_f64: bool,
    /// Float16 widened to float32 by the GPU's own conversion, with float16
    /// denormals kept (DenormPreserve 16, allowed beside the 32- and 64-bit
    /// modes the kernels declare); otherwise in software (docs/log/M173).
    pub f16_widen_hw: bool,
    /// Shaders can ask for float16 NaN/inf/signed zero to be kept.
    pub nan_preserve_f16: bool,
    /// Float32 narrowed to float16 by the GPU's conversion, rounded to
    /// nearest even (RoundingModeRTE 16) with float16 denormals kept;
    /// otherwise in software (docs/log/M174). 0 where off, else the float
    /// widths (bits 16, 32, 64) whose RoundingModeRTE the kernels declare:
    /// 16, and the others the device's rounding-mode independence ties to it.
    pub f16_narrow_rte: u32,
    pub subgroup_size: u32,
    /// Subgroup operations available to compute shaders (none if compute is
    /// not among the device's subgroup stages).
    pub subgroup_ops: vk::SubgroupFeatureFlags,
    /// VK_EXT_subgroup_size_control (core in 1.3) with full subgroups, for
    /// compute: a pipeline can then require a subgroup size.
    pub subgroup_size_control: bool,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    /// VK_KHR_cooperative_matrix with 16 x 16 x 16 float16 products into
    /// float32 at subgroup scope, in subgroups of 32 (gemmcm.slang), with
    /// what that kernel also needs: float16 arithmetic and storage, the
    /// Vulkan memory model with device scope, 24 KiB of shared memory (its
    /// medium and small tiles; the large tile and convcm need 38 KiB, M207).
    pub cooperative_matrix_f16: bool,
    /// The same for bfloat16 A and B (VK_KHR_shader_bfloat16's
    /// shaderBFloat16Type and shaderBFloat16CooperativeMatrix).
    pub cooperative_matrix_bf16: bool,
    /// The GPU's streaming multiprocessors or compute units (NVIDIA SMs, AMD
    /// CUs, Arm shader cores, Intel Xe cores), 0 where unknown: matrix
    /// products choose their tile shape and split k by it
    /// (csrc/linalg.cpp). From VK_NV_shader_sm_builtins,
    /// VK_AMD_shader_core_properties(2) or VK_ARM_shader_core_builtins, else
    /// a table of Intel device IDs; `TORCH_VK_COMPUTE_UNITS` overrides it.
    pub compute_units: u32,
    pub max_shared_memory: u32,
    /// maxComputeWorkGroupCount: workgroups per dispatch along x, y and z
    /// (Vulkan guarantees 65,535 each).
    pub max_workgroup_count: [u32; 3],
    pub max_push_constants: u32,
    pub max_allocation_size: u64,
    pub max_buffer_size: u64,
    /// A memory type that is device-local *and* host-visible + coherent:
    /// on integrated GPUs this lets CPU and GPU share tensors without copies.
    pub unified_memory_type: Option<u32>,
}

impl Capabilities {
    /// The subgroup size for a kernel written for subgroups that prefers
    /// `preferred` lanes (gemmsg.slang: 16 for float32, 8 for float64, where a
    /// lane has more registers), or 0 where such kernels cannot run: they
    /// need size control with full subgroups, shuffles and broadcasts, and
    /// are instantiated for 8, 16 and 32 lanes. `TORCH_VK_SUBGROUP` overrides
    /// the preference (to test each size on one device).
    pub fn subgroup_size_for(&self, preferred: u32) -> u32 {
        let ops = vk::SubgroupFeatureFlags::SHUFFLE | vk::SubgroupFeatureFlags::BALLOT;
        if !self.subgroup_size_control || !self.subgroup_ops.contains(ops) {
            return 0;
        }
        let wanted = std::env::var("TORCH_VK_SUBGROUP").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(preferred);
        [wanted, preferred, 16, 8, 32]
            .into_iter()
            .find(|&s| [8, 16, 32].contains(&s) && s >= self.min_subgroup_size && s <= self.max_subgroup_size)
            .unwrap_or(0)
    }

    /// The subgroup size for a kernel written for exactly `lanes` lanes with
    /// shuffles (gemm4s.slang: 16, on Arm GPUs), or 0 where it cannot run:
    /// `lanes` where a pipeline can require that size (size control with
    /// full subgroups), or where it is the device's only subgroup size.
    pub fn subgroup_size_exact(&self, lanes: u32) -> u32 {
        if !self.subgroup_ops.contains(vk::SubgroupFeatureFlags::SHUFFLE) {
            return 0;
        }
        let fits = if self.subgroup_size_control {
            lanes >= self.min_subgroup_size && lanes <= self.max_subgroup_size
        } else {
            self.subgroup_size == lanes
        };
        if fits { lanes } else { 0 }
    }
}

/// One Vulkan device with one compute queue.
///
/// Set `TORCH_VK_VALIDATE=1` to enable the Khronos validation layer (with
/// synchronization and best-practices checks), or `TORCH_VK_VALIDATE=gpu`
/// for its GPU-assisted checks instead (every shader access through a buffer
/// device address is checked against the live allocations: much slower).
/// Every warning or error it reports is printed to stderr and counted in
/// [`validation_issues`].
pub struct Context {
    _entry: ash::Entry,
    instance: ash::Instance,
    debug: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    pub physical_device: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub queue_family: u32,
    pub device_name: String,
    /// PCI vendor ID (0x13B5 Arm, 0x8086 Intel, 0x10DE NVIDIA, ...).
    pub vendor_id: u32,
    /// A discrete GPU (its own memory and power budget).
    pub discrete: bool,
    /// An integrated GPU (sharing the CPU's memory; not a CPU implementation
    /// such as lavapipe).
    pub integrated: bool,
    pub caps: Capabilities,
    memory: vk::PhysicalDeviceMemoryProperties,
    /// On Vulkan 1.1 devices, the extension entry points of the 1.2 core
    /// functions used (buffer device addresses, timeline semaphores).
    khr: Option<(ash::khr::buffer_device_address::Device, ash::khr::timeline_semaphore::Device)>,
    /// VK_KHR_external_fence_fd, on Intel GPUs under Linux only: the stream
    /// exports each submission's fence as a sync_file to read the kernel's
    /// status for it (see [`crate::stream::intel_linux`]).
    pub fence_fd: Option<ash::khr::external_fence_fd::Device>,
    /// Valid bits of the compute queue's timestamps (0: it has none), and
    /// nanoseconds per timestamp tick: the stream times kernels with them to
    /// bound the GPU time queued (see [`crate::pacing`]).
    pub timestamp_bits: u32,
    pub timestamp_period: f32,
}

static VALIDATION_ISSUES: AtomicUsize = AtomicUsize::new(0);
static LAST_VALIDATION_MESSAGE: Mutex<String> = Mutex::new(String::new());

/// Number of validation warnings/errors reported so far in this process.
pub fn validation_issues() -> usize {
    VALIDATION_ISSUES.load(Ordering::Relaxed)
}

/// The most recent validation warning/error ("" if none yet).
pub fn last_validation_message() -> String {
    LAST_VALIDATION_MESSAGE.lock().map(|m| m.clone()).unwrap_or_default()
}

/// Whether `TORCH_VK_VALIDATE` asks for the validation layer.
pub fn validation_requested() -> bool {
    std::env::var("TORCH_VK_VALIDATE").is_ok_and(|v| !v.is_empty() && v != "0")
}

/// Whether `TORCH_VK_VALIDATE=gpu` asks for GPU-assisted validation.
fn gpu_validation_requested() -> bool {
    std::env::var("TORCH_VK_VALIDATE").is_ok_and(|v| v == "gpu")
}

/// A Vulkan physical device as `physical_devices` lists it.
#[derive(Clone, Debug, PartialEq)]
pub struct DeviceInfo {
    pub name: String,
    /// "discrete", "integrated", "virtual", "cpu" or "other".
    pub kind: &'static str,
}

fn device_kind(t: vk::PhysicalDeviceType) -> &'static str {
    match t {
        vk::PhysicalDeviceType::DISCRETE_GPU => "discrete",
        vk::PhysicalDeviceType::INTEGRATED_GPU => "integrated",
        vk::PhysicalDeviceType::VIRTUAL_GPU => "virtual",
        vk::PhysicalDeviceType::CPU => "cpu",
        _ => "other",
    }
}

/// Which of `devices` (in the order the Vulkan loader lists them) to use
/// (docs/log/M89). `wanted`, from `TORCH_VK_DEVICE`: an index into that
/// list, or a part of a device's name, case ignored (the first device that
/// matches). Unset or empty: the first discrete GPU, else the first
/// integrated one, else the first device.
pub fn choose_device(devices: &[DeviceInfo], wanted: Option<&str>) -> std::result::Result<usize, String> {
    if devices.is_empty() {
        return Err("no Vulkan device found".into());
    }
    let listing = || {
        devices.iter().enumerate().map(|(i, d)| format!("{i}: {} ({})", d.name, d.kind)).collect::<Vec<_>>().join(", ")
    };
    match wanted.map(str::trim).filter(|w| !w.is_empty()) {
        None => {
            let rank = |d: &DeviceInfo| match d.kind {
                "discrete" => 0,
                "integrated" => 1,
                _ => 2,
            };
            Ok((0..devices.len()).min_by_key(|&i| rank(&devices[i])).unwrap_or(0))
        }
        Some(w) => {
            let found = match w.parse::<usize>() {
                Ok(i) => (i < devices.len()).then_some(i),
                Err(_) => {
                    let w = w.to_lowercase();
                    devices.iter().position(|d| d.name.to_lowercase().contains(&w))
                }
            };
            found.ok_or_else(|| format!("TORCH_VK_DEVICE={w} matches none of the Vulkan devices: {}", listing()))
        }
    }
}

/// The devices "vk:0", "vk:1", ... are (docs/log/M150): `TORCH_VK_DEVICE`
/// as a comma-separated list of choices for `choose_device` (`"1,0"`,
/// `"nvidia,llvmpipe"`), in that order; unset or empty, the one device
/// `choose_device` picks by itself. A device listed twice gives two Vulkan
/// devices on it, each with its own memory and queue (for tests of several
/// devices on a machine with one).
pub fn choose_devices(devices: &[DeviceInfo], wanted: Option<&str>) -> std::result::Result<Vec<usize>, String> {
    let Some(w) = wanted.map(str::trim).filter(|w| !w.is_empty()) else {
        return Ok(vec![choose_device(devices, None)?]);
    };
    let mut chosen = Vec::new();
    for part in w.split(',') {
        if part.trim().is_empty() {
            return Err(format!("TORCH_VK_DEVICE={w} has an empty entry"));
        }
        chosen.push(choose_device(devices, Some(part))?);
    }
    Ok(chosen)
}

/// How many devices `choose_devices` gives for `TORCH_VK_DEVICE`, without
/// looking at the devices (an entry that matches none is an error when its
/// device starts).
pub fn visible_device_count() -> usize {
    match std::env::var("TORCH_VK_DEVICE") {
        Ok(w) if !w.trim().is_empty() => w.split(',').count(),
        _ => 1,
    }
}

/// Every Vulkan physical device the loader finds, in its order (the order
/// `TORCH_VK_DEVICE`'s indices count in), from an instance of its own: it
/// does not start torch-vulkan's device.
pub fn physical_devices() -> Result<Vec<DeviceInfo>> {
    unsafe {
        let entry = ash::Entry::load()?;
        let app = vk::ApplicationInfo::default().application_name(c"torch-vulkan").api_version(vk::API_VERSION_1_3);
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)?;
        let devices = instance.enumerate_physical_devices().map(|list| {
            list.iter().map(|&pd| device_info(&instance, pd)).collect::<Vec<_>>()
        });
        instance.destroy_instance(None);
        Ok(devices?)
    }
}

unsafe fn device_info(instance: &ash::Instance, pd: vk::PhysicalDevice) -> DeviceInfo {
    let props = instance.get_physical_device_properties(pd);
    DeviceInfo {
        name: props.device_name_as_c_str().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
        kind: device_kind(props.device_type),
    }
}

unsafe extern "system" fn on_validation_message(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _kind: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut c_void,
) -> vk::Bool32 {
    let message = if data.is_null() || (*data).p_message.is_null() {
        "<no message>".into()
    } else {
        CStr::from_ptr((*data).p_message).to_string_lossy()
    };
    // The layer's notes on its own settings (which GPU-assisted checks it
    // turned off for this device) are not issues, nor is the loader's note
    // that it found the layer through a symlink.
    if message.contains("Information with the layer settings provided")
        || message.contains("validation is adjusting settings")
        || message.contains("was found to differ from OS loaded path")
    {
        return vk::FALSE;
    }
    VALIDATION_ISSUES.fetch_add(1, Ordering::Relaxed);
    if let Ok(mut last) = LAST_VALIDATION_MESSAGE.lock() {
        *last = message.to_string();
    }
    eprintln!("[vulkan {severity:?}] {message}");
    vk::FALSE
}

fn messenger_info() -> vk::DebugUtilsMessengerCreateInfoEXT<'static> {
    vk::DebugUtilsMessengerCreateInfoEXT::default()
        .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
        .message_type(
            vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
        )
        .pfn_user_callback(Some(on_validation_message))
}

impl Context {
    /// The context of "vk:0".
    pub fn new() -> Result<Self> {
        Self::new_on(0)
    }

    /// The context of "vk:`ordinal`" (`choose_devices`).
    pub fn new_on(ordinal: usize) -> Result<Self> {
        unsafe {
            let entry = ash::Entry::load()?;
            let app = vk::ApplicationInfo::default().application_name(c"torch-vulkan").api_version(vk::API_VERSION_1_3);

            let validate = validation_requested();
            let layers = [c"VK_LAYER_KHRONOS_validation".as_ptr()];
            let extensions = [ash::ext::debug_utils::NAME.as_ptr()];
            let checks: &[vk::ValidationFeatureEnableEXT] = if gpu_validation_requested() {
                &[vk::ValidationFeatureEnableEXT::GPU_ASSISTED, vk::ValidationFeatureEnableEXT::GPU_ASSISTED_RESERVE_BINDING_SLOT]
            } else {
                &[vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION, vk::ValidationFeatureEnableEXT::BEST_PRACTICES]
            };
            let mut features = vk::ValidationFeaturesEXT::default().enabled_validation_features(checks);
            let mut instance_messenger = messenger_info();
            let mut info = vk::InstanceCreateInfo::default().application_info(&app);
            if validate {
                info = info
                    .enabled_layer_names(&layers)
                    .enabled_extension_names(&extensions)
                    .push_next(&mut features)
                    .push_next(&mut instance_messenger);
            }
            let instance = entry.create_instance(&info, None)?;
            let debug = if validate {
                let utils = ash::ext::debug_utils::Instance::new(&entry, &instance);
                let messenger = utils.create_debug_utils_messenger(&messenger_info(), None)?;
                Some((utils, messenger))
            } else {
                None
            };

            // TORCH_VK_DEVICE's (the `ordinal`-th of its list), else a
            // discrete GPU, then integrated, then anything.
            let devices = instance.enumerate_physical_devices()?;
            let infos: Vec<DeviceInfo> = devices.iter().map(|&pd| device_info(&instance, pd)).collect();
            let wanted = std::env::var("TORCH_VK_DEVICE").ok();
            let chosen = choose_devices(&infos, wanted.as_deref())?;
            let Some(&index) = chosen.get(ordinal) else {
                return Err(format!("vk:{ordinal} does not exist: there are {} devices (TORCH_VK_DEVICE)", chosen.len()).into());
            };
            let physical_device = devices[index];
            let props = instance.get_physical_device_properties(physical_device);
            let device_name = props.device_name_as_c_str()?.to_string_lossy().into_owned();

            let exts = device_extensions(&instance, physical_device);
            let api = effective_api_version(props.api_version);
            let caps = query_capabilities(&entry, &instance, physical_device, &props, api, &exts);
            // (shaderInt64 and shaderFloat64 are optional: see kernels.rs)
            for (ok, what) in [
                (caps.buffer_device_address, "bufferDeviceAddress"),
                (caps.scalar_block_layout, "scalarBlockLayout"),
                (caps.timeline_semaphore, "timelineSemaphore"),
            ] {
                if !ok {
                    return Err(format!("{device_name} lacks required feature {what}").into());
                }
            }

            let families = instance.get_physical_device_queue_family_properties(physical_device);
            let queue_family =
                families.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)).ok_or("no compute queue")? as u32;
            let timestamp_period = props.limits.timestamp_period;
            let timestamp_bits = if timestamp_period > 0.0 { families[queue_family as usize].timestamp_valid_bits } else { 0 };

            // The features through their own structures (core since Vulkan
            // 1.2, extensions before), so that Vulkan 1.1 devices work too;
            // on those the extensions are enabled by name.
            let mut bda = vk::PhysicalDeviceBufferDeviceAddressFeatures::default().buffer_device_address(true);
            let mut sbl = vk::PhysicalDeviceScalarBlockLayoutFeatures::default().scalar_block_layout(true);
            let mut tls = vk::PhysicalDeviceTimelineSemaphoreFeatures::default().timeline_semaphore(true);
            let mut vmm = vk::PhysicalDeviceVulkanMemoryModelFeatures::default()
                .vulkan_memory_model(caps.vulkan_memory_model)
                .vulkan_memory_model_device_scope(caps.vulkan_memory_model_device_scope);
            let mut f16i8 =
                vk::PhysicalDeviceShaderFloat16Int8Features::default().shader_float16(caps.shader_float16).shader_int8(caps.shader_int8);
            let mut s8 = vk::PhysicalDevice8BitStorageFeatures::default().storage_buffer8_bit_access(caps.storage_buffer_8bit);
            let mut s16 = vk::PhysicalDevice16BitStorageFeatures::default().storage_buffer16_bit_access(caps.storage_buffer_16bit);
            let core = vk::PhysicalDeviceFeatures::default()
                .shader_float64(caps.shader_float64)
                .shader_int64(caps.shader_int64)
                .shader_int16(caps.shader_int16);
            let has = |e: &CStr| exts.iter().any(|x| x.as_c_str() == e);
            let mut names: Vec<*const std::ffi::c_char> = Vec::new();
            if api < vk::API_VERSION_1_2 {
                for (e, wanted) in [
                    (ash::khr::buffer_device_address::NAME, true),
                    (ash::ext::scalar_block_layout::NAME, true),
                    (ash::khr::timeline_semaphore::NAME, true),
                    (ash::khr::vulkan_memory_model::NAME, caps.vulkan_memory_model),
                    (ash::khr::shader_float16_int8::NAME, caps.shader_float16 || caps.shader_int8),
                    (ash::khr::_8bit_storage::NAME, caps.storage_buffer_8bit),
                    (ash::khr::shader_float_controls::NAME, caps.float_controls),
                ] {
                    if wanted && has(e) {
                        names.push(e.as_ptr());
                    }
                }
            }
            if caps.subgroup_size_control && api < vk::API_VERSION_1_3 {
                names.push(ash::ext::subgroup_size_control::NAME.as_ptr());
            }
            if caps.cooperative_matrix_f16 || caps.cooperative_matrix_bf16 {
                names.push(ash::khr::cooperative_matrix::NAME.as_ptr());
            }
            if caps.cooperative_matrix_bf16 {
                names.push(SHADER_BFLOAT16_NAME.as_ptr());
            }
            let fence_fd = crate::stream::intel_linux(props.vendor_id) && has(ash::khr::external_fence_fd::NAME) && {
                let info = vk::PhysicalDeviceExternalFenceInfo::default().handle_type(vk::ExternalFenceHandleTypeFlags::SYNC_FD);
                let mut ext = vk::ExternalFenceProperties::default();
                instance.get_physical_device_external_fence_properties(physical_device, &info, &mut ext);
                ext.external_fence_features.contains(vk::ExternalFenceFeatureFlags::EXPORTABLE)
            };
            if fence_fd {
                names.push(ash::khr::external_fence_fd::NAME.as_ptr());
            }
            let priorities = [1.0];
            let queue_info = vk::DeviceQueueCreateInfo::default().queue_family_index(queue_family).queue_priorities(&priorities);
            let mut device_info = vk::DeviceCreateInfo::default()
                .queue_create_infos(std::slice::from_ref(&queue_info))
                .enabled_extension_names(&names)
                .enabled_features(&core)
                .push_next(&mut bda)
                .push_next(&mut sbl)
                .push_next(&mut tls)
                .push_next(&mut s16);
            if caps.vulkan_memory_model {
                device_info = device_info.push_next(&mut vmm);
            }
            if caps.shader_float16 || caps.shader_int8 {
                device_info = device_info.push_next(&mut f16i8);
            }
            if caps.storage_buffer_8bit {
                device_info = device_info.push_next(&mut s8);
            }
            let mut ssc = vk::PhysicalDeviceSubgroupSizeControlFeatures::default()
                .subgroup_size_control(true)
                .compute_full_subgroups(true);
            if caps.subgroup_size_control {
                device_info = device_info.push_next(&mut ssc);
            }
            let mut coop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
            if caps.cooperative_matrix_f16 || caps.cooperative_matrix_bf16 {
                device_info = device_info.push_next(&mut coop);
            }
            let mut bf16 = ShaderBfloat16Features {
                shader_bfloat16_type: vk::TRUE,
                shader_bfloat16_cooperative_matrix: vk::TRUE,
                ..ShaderBfloat16Features::default()
            };
            if caps.cooperative_matrix_bf16 {
                device_info = device_info.push_next(&mut bf16);
            }
            let device = instance.create_device(physical_device, &device_info, None)?;
            let queue = device.get_device_queue(queue_family, 0);
            let memory = instance.get_physical_device_memory_properties(physical_device);

            let khr = (api < vk::API_VERSION_1_2).then(|| {
                (ash::khr::buffer_device_address::Device::new(&instance, &device),
                 ash::khr::timeline_semaphore::Device::new(&instance, &device))
            });
            let fence_fd = fence_fd.then(|| ash::khr::external_fence_fd::Device::new(&instance, &device));
            Ok(Self { _entry: entry, instance, debug, physical_device, device, queue, queue_family, device_name, vendor_id: props.vendor_id, discrete: props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU, integrated: props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU, caps, memory, khr, fence_fd, timestamp_bits, timestamp_period })
        }
    }

    /// vkGetBufferDeviceAddress (core 1.2, or its KHR extension on 1.1).
    ///
    /// # Safety
    ///
    /// The same as for the Vulkan call: the handles must belong to this device and be valid.
    pub unsafe fn buffer_device_address(&self, buffer: vk::Buffer) -> u64 {
        let info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        match &self.khr {
            Some((bda, _)) => bda.get_buffer_device_address(&info),
            None => self.device.get_buffer_device_address(&info),
        }
    }

    /// vkGetSemaphoreCounterValue (core 1.2, or KHR on 1.1).
    ///
    /// # Safety
    ///
    /// The same as for the Vulkan call: the handles must belong to this device and be valid.
    pub unsafe fn semaphore_counter_value(&self, semaphore: vk::Semaphore) -> std::result::Result<u64, vk::Result> {
        match &self.khr {
            Some((_, tls)) => tls.get_semaphore_counter_value(semaphore),
            None => self.device.get_semaphore_counter_value(semaphore),
        }
    }

    /// vkWaitSemaphores (core 1.2, or KHR on 1.1).
    ///
    /// # Safety
    ///
    /// The same as for the Vulkan call: the handles must belong to this device and be valid.
    pub unsafe fn wait_semaphores(&self, info: &vk::SemaphoreWaitInfo, timeout: u64) -> std::result::Result<(), vk::Result> {
        match &self.khr {
            Some((_, tls)) => tls.wait_semaphores(info, timeout),
            None => self.device.wait_semaphores(info, timeout),
        }
    }

    pub fn memory_heaps(&self) -> &[vk::MemoryHeap] {
        &self.memory.memory_heaps[..self.memory.memory_heap_count as usize]
    }

    /// The physical device's properties (IDs, driver version, pipeline cache UUID, limits).
    pub fn properties(&self) -> vk::PhysicalDeviceProperties {
        unsafe { self.instance.get_physical_device_properties(self.physical_device) }
    }

    /// The device's memory types (each in one of [`Self::memory_heaps`]).
    pub fn memory_types(&self) -> &[vk::MemoryType] {
        &self.memory.memory_types[..self.memory.memory_type_count as usize]
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
            if let Some((utils, messenger)) = self.debug.take() {
                utils.destroy_debug_utils_messenger(messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

unsafe fn device_extensions(instance: &ash::Instance, pd: vk::PhysicalDevice) -> Vec<std::ffi::CString> {
    instance
        .enumerate_device_extension_properties(pd)
        .unwrap_or_default()
        .iter()
        .filter_map(|e| e.extension_name_as_c_str().ok().map(|c| c.to_owned()))
        .collect()
}

/// The device's API version, or 1.1 with `TORCH_VK_API=1.1` (to exercise the
/// Vulkan 1.1 path, with extensions by name, on a newer device).
fn effective_api_version(device: u32) -> u32 {
    match std::env::var("TORCH_VK_API").as_deref() {
        Ok("1.1") => device.min(vk::API_VERSION_1_1),
        _ => device,
    }
}

/// VK_KHR_shader_bfloat16 (newer than ash 0.38's headers): the extension's
/// name, its feature structure and the bfloat16 component type.
const SHADER_BFLOAT16_NAME: &CStr = c"VK_KHR_shader_bfloat16";
const COMPONENT_TYPE_BFLOAT16: vk::ComponentTypeKHR = vk::ComponentTypeKHR::from_raw(1_000_141_000);

#[repr(C)]
#[derive(Clone, Copy)]
struct ShaderBfloat16Features {
    s_type: vk::StructureType,
    p_next: *mut std::ffi::c_void,
    shader_bfloat16_type: vk::Bool32,
    shader_bfloat16_dot_product: vk::Bool32,
    shader_bfloat16_cooperative_matrix: vk::Bool32,
}

impl Default for ShaderBfloat16Features {
    fn default() -> Self {
        Self {
            s_type: vk::StructureType::from_raw(1_000_141_000),
            p_next: std::ptr::null_mut(),
            shader_bfloat16_type: vk::FALSE,
            shader_bfloat16_dot_product: vk::FALSE,
            shader_bfloat16_cooperative_matrix: vk::FALSE,
        }
    }
}

// (a structure that leads with sType and pNext, as the chains require)
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for ShaderBfloat16Features {}
unsafe impl vk::ExtendsDeviceCreateInfo for ShaderBfloat16Features {}

/// Whether `TORCH_VK_DISABLE` (comma-separated: int64, float64, int16,
/// float16, int8, storage16, storage8, denorm, subgroups, coopmat, bfloat16) names
/// `what`: the feature is then treated as missing, to test the paths for
/// devices without it (Mali GPUs have neither int64 nor float64; "subgroups"
/// hides subgroup size control, so no kernel written for subgroups runs;
/// "coopmat" hides cooperative matrices).
fn disabled(what: &str) -> bool {
    std::env::var("TORCH_VK_DISABLE").is_ok_and(|v| v.split(',').any(|x| x.trim() == what))
}

/// Whether float16 converted by the GPU keeps float16 denormals, for the
/// widening (docs/log/M173) and the narrowing (M174): float16 arithmetic and
/// 16-bit storage,
/// and a DenormPreserve 16 mode the device keeps beside the kernels' 32- and
/// 64-bit DenormPreserve modes. Under 32_BIT_ONLY independence the 16- and
/// 64-bit modes must be the same; under NONE all three must.
fn f16_denorms_kept(fc: &vk::PhysicalDeviceFloatControlsProperties, float_controls: bool, float16: bool, storage16: bool) -> bool {
    let b = |v: vk::Bool32| v == vk::TRUE;
    let (p16, p32, p64) = (b(fc.shader_denorm_preserve_float16), b(fc.shader_denorm_preserve_float32), b(fc.shader_denorm_preserve_float64));
    let consistent = match fc.denorm_behavior_independence {
        vk::ShaderFloatControlsIndependence::ALL => true,
        vk::ShaderFloatControlsIndependence::TYPE_32_ONLY => p64,
        _ => p32 && p64,
    };
    float_controls && float16 && storage16 && p16 && consistent && !disabled("denorm")
}

/// The RoundingModeRTE widths for float16 narrowed by the GPU's conversion
/// (docs/log/M174), or 0: round to nearest even for float16, allowed beside
/// the 32- and 64-bit rounding (under 32_BIT_ONLY independence the 16- and
/// 64-bit modes must be the same, so both are RTE; under NONE all three),
/// on a device that keeps float16 denormals as for the widening.
fn f16_narrow_rte(fc: &vk::PhysicalDeviceFloatControlsProperties, denorms_kept: bool) -> u32 {
    let b = |v: vk::Bool32| v == vk::TRUE;
    let (r16, r32, r64) =
        (b(fc.shader_rounding_mode_rte_float16), b(fc.shader_rounding_mode_rte_float32), b(fc.shader_rounding_mode_rte_float64));
    let widths = match fc.rounding_mode_independence {
        vk::ShaderFloatControlsIndependence::ALL if r16 => 16,
        vk::ShaderFloatControlsIndependence::TYPE_32_ONLY if r16 && r64 => 16 | 64,
        vk::ShaderFloatControlsIndependence::NONE if r16 && r32 && r64 => 16 | 32 | 64,
        _ => 0,
    };
    if denorms_kept && !disabled("f16narrow") { widths } else { 0 }
}

unsafe fn query_capabilities(
    entry: &ash::Entry,
    instance: &ash::Instance,
    pd: vk::PhysicalDevice,
    props: &vk::PhysicalDeviceProperties,
    api: u32,
    exts: &[std::ffi::CString],
) -> Capabilities {
    let has = |e: &CStr| exts.iter().any(|x| x.as_c_str() == e);
    // (each structure only where the device knows it: core in 1.2, or its extension)
    let promoted = |e: &CStr| api >= vk::API_VERSION_1_2 || has(e);
    let mut bda = vk::PhysicalDeviceBufferDeviceAddressFeatures::default();
    let mut sbl = vk::PhysicalDeviceScalarBlockLayoutFeatures::default();
    let mut tls = vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
    let mut vmm = vk::PhysicalDeviceVulkanMemoryModelFeatures::default();
    let mut f16i8 = vk::PhysicalDeviceShaderFloat16Int8Features::default();
    let mut s8 = vk::PhysicalDevice8BitStorageFeatures::default();
    let mut s16 = vk::PhysicalDevice16BitStorageFeatures::default();
    let size_control = api >= vk::API_VERSION_1_3 || has(ash::ext::subgroup_size_control::NAME);
    let mut ssc = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
    let has_coop = has(ash::khr::cooperative_matrix::NAME);
    let mut coop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
    let has_bf16 = has(SHADER_BFLOAT16_NAME);
    let mut bf16 = ShaderBfloat16Features::default();
    let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut s16);
    if has_coop {
        features = features.push_next(&mut coop);
    }
    if has_bf16 {
        features = features.push_next(&mut bf16);
    }
    if size_control {
        features = features.push_next(&mut ssc);
    }
    if promoted(ash::khr::buffer_device_address::NAME) {
        features = features.push_next(&mut bda);
    }
    if promoted(ash::ext::scalar_block_layout::NAME) {
        features = features.push_next(&mut sbl);
    }
    if promoted(ash::khr::timeline_semaphore::NAME) {
        features = features.push_next(&mut tls);
    }
    if promoted(ash::khr::vulkan_memory_model::NAME) {
        features = features.push_next(&mut vmm);
    }
    if promoted(ash::khr::shader_float16_int8::NAME) {
        features = features.push_next(&mut f16i8);
    }
    if promoted(ash::khr::_8bit_storage::NAME) {
        features = features.push_next(&mut s8);
    }
    instance.get_physical_device_features2(pd, &mut features);
    let core = features.features;

    let float_controls = promoted(ash::khr::shader_float_controls::NAME);
    let maintenance4 = api >= vk::API_VERSION_1_3 || has(ash::khr::maintenance4::NAME);
    let mut sub = vk::PhysicalDeviceSubgroupProperties::default();
    let mut fc = vk::PhysicalDeviceFloatControlsProperties::default();
    let mut m3 = vk::PhysicalDeviceMaintenance3Properties::default();
    let mut m4 = vk::PhysicalDeviceMaintenance4Properties::default();
    let mut sscp = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut sm = vk::PhysicalDeviceShaderSMBuiltinsPropertiesNV::default();
    let mut amd = vk::PhysicalDeviceShaderCorePropertiesAMD::default();
    let mut amd2 = vk::PhysicalDeviceShaderCoreProperties2AMD::default();
    let mut arm = vk::PhysicalDeviceShaderCoreBuiltinsPropertiesARM::default();
    let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut sub).push_next(&mut m3);
    let has_sm = has(ash::nv::shader_sm_builtins::NAME);
    let has_amd = has(ash::amd::shader_core_properties::NAME);
    let has_amd2 = has(ash::amd::shader_core_properties2::NAME);
    let has_arm = has(ash::arm::shader_core_builtins::NAME);
    if has_sm {
        properties = properties.push_next(&mut sm);
    }
    if has_amd {
        properties = properties.push_next(&mut amd);
    }
    if has_amd2 {
        properties = properties.push_next(&mut amd2);
    }
    if has_arm {
        properties = properties.push_next(&mut arm);
    }
    if float_controls {
        properties = properties.push_next(&mut fc);
    }
    if maintenance4 {
        properties = properties.push_next(&mut m4);
    }
    if size_control {
        properties = properties.push_next(&mut sscp);
    }
    instance.get_physical_device_properties2(pd, &mut properties);
    let subgroup_ops = if sub.supported_stages.contains(vk::ShaderStageFlags::COMPUTE) && !disabled("subgroups") {
        sub.supported_operations
    } else {
        vk::SubgroupFeatureFlags::empty()
    };
    let subgroup_size_control = size_control
        && ssc.subgroup_size_control == vk::TRUE
        && ssc.compute_full_subgroups == vk::TRUE
        && sscp.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE)
        && !disabled("subgroups");
    let (min_size, max_size) =
        if subgroup_size_control { (sscp.min_subgroup_size, sscp.max_subgroup_size) } else { (sub.subgroup_size, sub.subgroup_size) };
    // The cooperative-matrix shapes the device multiplies: gemmcm.slang's is
    // 16 x 16 x 16, float16 (or bfloat16) A and B into float32 C, one
    // subgroup each.
    let shapes = if has_coop && coop.cooperative_matrix == vk::TRUE {
        let ext = ash::khr::cooperative_matrix::Instance::new(entry, instance);
        ext.get_physical_device_cooperative_matrix_properties(pd)
            .unwrap_or_default()
            .iter()
            .filter(|c| {
                (c.m_size, c.n_size, c.k_size) == (16, 16, 16)
                    && c.a_type == c.b_type
                    && c.c_type == vk::ComponentTypeKHR::FLOAT32
                    && c.result_type == vk::ComponentTypeKHR::FLOAT32
                    && c.scope == vk::ScopeKHR::SUBGROUP
            })
            .map(|c| c.a_type)
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let coop_f16_shape = shapes.contains(&vk::ComponentTypeKHR::FLOAT16);
    let coop_bf16_shape = shapes.contains(&COMPONENT_TYPE_BFLOAT16);
    let compute_units = std::env::var("TORCH_VK_COMPUTE_UNITS").ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(
        if has_sm && sm.shader_sm_count > 0 {
            sm.shader_sm_count
        } else if has_amd2 && amd2.active_compute_unit_count > 0 {
            amd2.active_compute_unit_count
        } else if has_amd && amd.compute_units_per_shader_array > 0 {
            amd.shader_engine_count * amd.shader_arrays_per_engine_count * amd.compute_units_per_shader_array
        } else if has_arm && arm.shader_core_count > 0 {
            arm.shader_core_count
        } else {
            intel_xe_cores(props.vendor_id, props.device_id)
        },
    );


    let memory = instance.get_physical_device_memory_properties(pd);
    let unified = vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let unified_memory_type = (0..memory.memory_type_count).find(|&i| memory.memory_types[i as usize].property_flags.contains(unified));

    let b = |v: vk::Bool32| v == vk::TRUE;
    let f16_denorms = f16_denorms_kept(&fc, float_controls, b(f16i8.shader_float16) && !disabled("float16"), b(s16.storage_buffer16_bit_access));
    // what gemmcm.slang needs besides its fragment types
    let coop_base = subgroup_size_control
        && (min_size..=max_size).contains(&32)
        && props.limits.max_compute_shared_memory_size >= 24576
        && b(s16.storage_buffer16_bit_access)
        && b(vmm.vulkan_memory_model)
        && b(vmm.vulkan_memory_model_device_scope)
        && !disabled("storage16")
        && !disabled("coopmat");
    Capabilities {
        api_version: props.api_version,
        shader_float64: b(core.shader_float64) && !disabled("float64"),
        shader_int64: b(core.shader_int64) && !disabled("int64"),
        shader_int16: b(core.shader_int16) && !disabled("int16"),
        shader_float16: b(f16i8.shader_float16) && !disabled("float16"),
        shader_int8: b(f16i8.shader_int8) && !disabled("int8"),
        buffer_device_address: b(bda.buffer_device_address),
        scalar_block_layout: b(sbl.scalar_block_layout),
        vulkan_memory_model: b(vmm.vulkan_memory_model),
        vulkan_memory_model_device_scope: b(vmm.vulkan_memory_model_device_scope),
        timeline_semaphore: b(tls.timeline_semaphore),
        storage_buffer_16bit: b(s16.storage_buffer16_bit_access) && !disabled("storage16"),
        storage_buffer_8bit: b(s8.storage_buffer8_bit_access) && !disabled("storage8"),
        float_controls,
        denorm_preserve_f32: float_controls && b(fc.shader_denorm_preserve_float32) && !disabled("denorm"),
        denorm_preserve_f64: float_controls && b(fc.shader_denorm_preserve_float64) && !disabled("denorm"),
        nan_preserve_f64: float_controls && b(fc.shader_signed_zero_inf_nan_preserve_float64) && !disabled("nanpreserve"),
        f16_widen_hw: f16_denorms && !disabled("f16hw"),
        f16_narrow_rte: f16_narrow_rte(&fc, f16_denorms),
        nan_preserve_f16: float_controls && b(fc.shader_signed_zero_inf_nan_preserve_float16) && !disabled("nanpreserve"),
        subgroup_size: sub.subgroup_size,
        subgroup_ops,
        subgroup_size_control,
        min_subgroup_size: min_size,
        max_subgroup_size: max_size,
        cooperative_matrix_f16: coop_base && coop_f16_shape && b(f16i8.shader_float16) && !disabled("float16"),
        cooperative_matrix_bf16: coop_base
            && coop_bf16_shape
            && has_bf16
            && b(bf16.shader_bfloat16_type)
            && b(bf16.shader_bfloat16_cooperative_matrix)
            && !disabled("bfloat16"),
        compute_units,
        max_shared_memory: props.limits.max_compute_shared_memory_size,
        max_workgroup_count: props.limits.max_compute_work_group_count,
        max_push_constants: props.limits.max_push_constants_size,
        max_allocation_size: m3.max_memory_allocation_size,
        // (without maintenance4: no stated limit beyond one allocation's)
        max_buffer_size: if maintenance4 { m4.max_buffer_size } else { m3.max_memory_allocation_size },
        unified_memory_type,
    }
}

/// Xe cores of Intel's discrete GPUs by PCI device ID (their drivers report
/// no core count), 0 for other devices: Arc A-series and B-series, from
/// Intel's specifications.
fn intel_xe_cores(vendor: u32, device: u32) -> u32 {
    if vendor != 0x8086 {
        return 0;
    }
    match device {
        0x56A6 => 6,                   // A310
        0x5693 | 0x56A5 | 0x56B1 => 8, // A370M, A380, Pro A40/A50
        0x5697 => 12,                  // A530M
        0x5692 | 0x56B3 => 16,         // A550M, Pro A60
        0x56A2 => 24,                  // A580
        0x5691 | 0x56A1 => 28,         // A730M, A750
        0x56A0 | 0x5690 => 32,         // A770, A770M
        0xE212 => 16,                  // Pro B50
        0xE20C => 18,                  // B570
        0xE20B | 0xE211 => 20,         // B580, Pro B60
        _ => 0,
    }
}

pub fn version_string(v: u32) -> String {
    format!("{}.{}.{}", vk::api_version_major(v), vk::api_version_minor(v), vk::api_version_patch(v))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn devices() -> Vec<DeviceInfo> {
        [("llvmpipe (LLVM 19.1.7, 256 bits)", "cpu"), ("Intel(R) UHD Graphics 620", "integrated"), ("NVIDIA L40S", "discrete")]
            .iter()
            .map(|&(name, kind)| DeviceInfo { name: name.into(), kind })
            .collect()
    }

    #[test]
    fn choose_device_prefers_discrete_then_integrated() {
        let d = devices();
        assert_eq!(choose_device(&d, None), Ok(2));
        assert_eq!(choose_device(&d, Some(" ")), Ok(2));
        assert_eq!(choose_device(&d[..2], None), Ok(1));
        assert_eq!(choose_device(&d[..1], None), Ok(0));
        assert!(choose_device(&[], None).is_err());
    }

    #[test]
    fn choose_devices_lists() {
        let d = devices();
        assert_eq!(choose_devices(&d, None), Ok(vec![2]));
        assert_eq!(choose_devices(&d, Some("")), Ok(vec![2]));
        assert_eq!(choose_devices(&d, Some("1")), Ok(vec![1]));
        assert_eq!(choose_devices(&d, Some("nvidia, 0")), Ok(vec![2, 0]));
        assert_eq!(choose_devices(&d, Some("0,1,2")), Ok(vec![0, 1, 2]));
        assert_eq!(choose_devices(&d, Some("0,llvmpipe")), Ok(vec![0, 0]));
        assert!(choose_devices(&d, Some("0,")).unwrap_err().contains("empty"));
        assert!(choose_devices(&d, Some("0,7")).unwrap_err().contains("matches none"));
    }

    #[test]
    fn choose_device_by_index_or_name() {
        let d = devices();
        assert_eq!(choose_device(&d, Some("0")), Ok(0));
        assert_eq!(choose_device(&d, Some(" 1 ")), Ok(1));
        assert_eq!(choose_device(&d, Some("llvmpipe")), Ok(0));
        assert_eq!(choose_device(&d, Some("nvidia")), Ok(2));
        assert_eq!(choose_device(&d, Some("Graphics")), Ok(1));
        let err = choose_device(&d, Some("3")).unwrap_err();
        assert!(err.contains("TORCH_VK_DEVICE=3") && err.contains("2: NVIDIA L40S (discrete)"), "{err}");
        assert!(choose_device(&d, Some("radeon")).is_err());
    }
}
