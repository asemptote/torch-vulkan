//! Time of creating one compute pipeline from a SPIR-V file with given
//! specialisation constants (scratch tool for docs/log on fused kernels).
//!
//!     pipe_time <spv> <cache-in|-> <cache-out|-> <word for id 0> <id 1> ...
//!
//! Prints the creation time and the pipeline cache data's size after it.

use std::time::Instant;

use ash::vk;
use vkcore::{Result, Runtime};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&args[1])?;
    let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let spec: Vec<u32> = args[4..].iter().map(|s| s.parse().unwrap()).collect();
    let rt = Runtime::new()?;
    let d = &rt.ctx.device;
    unsafe {
        let initial = if args[2] != "-" { std::fs::read(&args[2]).unwrap_or_default() } else { Vec::new() };
        let cache = d.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(&initial), None)?;
        let range = vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(128);
        let layout =
            d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(std::slice::from_ref(&range)), None)?;
        let module = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?;
        let entries: Vec<_> =
            (0..spec.len() as u32).map(|i| vk::SpecializationMapEntry::default().constant_id(i).offset(i * 4).size(4)).collect();
        let data: Vec<u8> = spec.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let spec_info = vk::SpecializationInfo::default().map_entries(&entries).data(&data);
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main")
            .specialization_info(&spec_info);
        let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
        let t = Instant::now();
        let result = d.create_compute_pipelines(cache, &[info], None);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let pipeline = result.map_err(|(_, e)| e)?[0];
        let out = d.get_pipeline_cache_data(cache)?;
        println!("{ms:10.1} ms   cache {} -> {} bytes   ({})", initial.len(), out.len(), rt.ctx.device_name);
        if args[3] != "-" {
            std::fs::write(&args[3], &out)?;
        }
        d.destroy_pipeline(pipeline, None);
        d.destroy_shader_module(module, None);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_pipeline_cache(cache, None);
    }
    Ok(())
}
