//! Any card through Vulkan: a [`Driver`] for [`gpu::driver::ComputeDevice`].
//!
//! Every maker's cards have Vulkan, with nothing to install but the graphics
//! driver, and it needs none of CUDA, ROCm or `OpenCL`. It is lower than those,
//! so more of the work is here:
//!
//! - memory is reached by plain addresses, as the kernels' parameter blocks have
//!   them, but it is copied by buffer and offset: [`Pieces`] finds one by the other;
//! - a stream is a list of commands that is being written, handed to the card
//!   when it is long enough or something is about to wait for it. A barrier
//!   before each command keeps them in order;
//! - an event is a number that the stream's semaphore is to reach;
//! - a kernel is a pipeline, compiled when it is first used, for groups of
//!   [`GROUP`] items.
//!
//! The kernels are a form of their own (`kernels::vulkan`): a shader for each.
//! They need Vulkan 1.2, and the features that [`refusal`] asks for.
//!
//! Needs a Vulkan loader (`libvulkan1`) and the card's driver at run time, and
//! nothing at build time.

#![allow(
    clippy::wildcard_imports,
    reason = "the table of driver calls and its types"
)]

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ffi::{CStr, CString, c_char, c_void};
use std::os::raw::{c_int, c_uchar, c_uint};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use anyhow::{Context as _, Result};
use ash::vk;

use gpu::cards::{GpuDevice, GpuVendor};
use gpu::driver::{Driver, Opened, api::*, env_is_on};

/// Vulkan.
pub static DRIVER: Driver = Driver {
    name: "vulkan",
    fixed_block: false,
    open: api,
    ordinals,
    image,
};

/// Items in a group: `GROUP` of `device/vulkan.py` in `rivet-kernels`.
const GROUP: u32 = 64;
/// The most groups in a launch that every card takes.
const GROUPS: u32 = 65535;
/// Commands in a list before it is handed to the card. Handing it over costs
/// tens of microseconds, and the card may be idle until then.
const COMMANDS: u32 = 32;

/// A driver need not have more than 4096 pieces of memory at once, and an encoder
/// has hundreds of small buffers. Those up to `SMALL` are parts of a `SHARED` one.
const SMALL: u64 = 1 << 20;
/// See [`SMALL`].
const SHARED: u64 = 16 << 20;
/// What a part of a shared buffer begins at a multiple of: more than any type or
/// any driver asks for.
const PART: u64 = 256;

const NVIDIA: u32 = 0x10DE;
const AMD: u32 = 0x1002;
const INTEL: u32 = 0x8086;

/// `VK_ERROR_INITIALIZATION_FAILED`, for a call that makes no sense.
const FAILED: vk::Result = vk::Result::ERROR_INITIALIZATION_FAILED;

/// The kernels of a name, after their length.
fn image(_: CUcontext, name: &'static str) -> Result<Vec<u8>> {
    let shaders = kernels::vulkan(name)?;
    let mut image = (shaders.len() as u64).to_ne_bytes().to_vec();
    image.extend_from_slice(&shaders);
    Ok(image)
}

/// The loader, and the cards it knows.
struct Vulkan {
    instance: ash::Instance,
    cards: Vec<Card>,
    // Last: the calls above are in it.
    _entry: ash::Entry,
}

struct Card {
    raw: vk::PhysicalDevice,
    vendor: u32,
    name: String,
    /// Where it is, as `0000:04:00.0`, if its driver says.
    slot: Option<String>,
    /// Why it cannot run the kernels, if it cannot.
    refusal: Option<String>,
    /// The queues that compute: their family, and how many it has.
    family: u32,
    queues: u32,
    /// The memory types for the card's own memory and for the host's.
    own: u32,
    host: u32,
}

/// Loaded once. A failure is not kept: it costs a file lookup.
fn vulkan() -> Result<&'static Vulkan> {
    static VULKAN: OnceLock<Vulkan> = OnceLock::new();
    static LOADING: Mutex<()> = Mutex::new(());
    let _loading = locked(&LOADING);
    if let Some(v) = VULKAN.get() {
        return Ok(v);
    }
    let loaded = Vulkan::load()?;
    Ok(VULKAN.get_or_init(|| loaded))
}

impl Vulkan {
    fn load() -> Result<Self> {
        // SAFETY: the loader's initialisers are its own.
        let entry = unsafe { ash::Entry::load() }
            .context("loading the Vulkan loader, libvulkan.so.1 (is libvulkan1 installed?)")?;
        let application = vk::ApplicationInfo::default()
            .application_name(c"rivet")
            .engine_name(c"rivet")
            .api_version(vk::API_VERSION_1_2);
        let info = vk::InstanceCreateInfo::default().application_info(&application);
        // SAFETY: the structs are ash's, and live through the call.
        let instance = unsafe { entry.create_instance(&info, None) }
            .context("starting Vulkan (is the card's driver installed?)")?;
        // SAFETY: a live instance.
        let all = unsafe { instance.enumerate_physical_devices() };
        let all = all.context("listing the cards that Vulkan knows");
        let any = env_is_on("RIVET_VULKAN_ANY");
        let cards = all.map(|all| {
            let cards = all.into_iter().map(|raw| Card::of(&instance, raw));
            cards
                .filter(|c| any || matches!(c.vendor, NVIDIA | AMD | INTEL))
                .collect()
        });
        match cards {
            Ok(cards) => Ok(Self {
                instance,
                cards,
                _entry: entry,
            }),
            Err(e) => {
                // SAFETY: nothing else has it.
                unsafe { instance.destroy_instance(None) };
                Err(e)
            }
        }
    }
}

impl Card {
    fn of(instance: &ash::Instance, raw: vk::PhysicalDevice) -> Self {
        // SAFETY: a card of this instance, here and below.
        let extensions = unsafe { instance.enumerate_device_extension_properties(raw) };
        let located = extensions.unwrap_or_default().iter().any(|e| {
            e.extension_name_as_c_str()
                .is_ok_and(|n| n == ash::ext::pci_bus_info::NAME)
        });
        let mut at = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
        let mut about = vk::PhysicalDeviceProperties2::default();
        if located {
            about = about.push_next(&mut at);
        }
        // SAFETY: as above; the chain is of structs that the card's driver knows.
        unsafe { instance.get_physical_device_properties2(raw, &mut about) };
        let of = about.properties;
        let slot = located.then(|| {
            format!(
                "{:04x}:{:02x}:{:02x}.{:x}",
                at.pci_domain, at.pci_bus, at.pci_device, at.pci_function
            )
        });
        let name = of.device_name_as_c_str().unwrap_or(c"a card");
        let name = name.to_string_lossy().into_owned();
        // SAFETY: as above.
        let families = unsafe { instance.get_physical_device_queue_family_properties(raw) };
        let computes = |f: &vk::QueueFamilyProperties| {
            f.queue_count > 0 && f.queue_flags.contains(vk::QueueFlags::COMPUTE)
        };
        // Queues that do not draw are not in the way of a desktop.
        let draws =
            |f: &vk::QueueFamilyProperties| f.queue_flags.contains(vk::QueueFlags::GRAPHICS);
        let family = (0u32..)
            .zip(&families)
            .filter(|(_, f)| computes(f))
            .min_by_key(|(_, f)| draws(f));
        // SAFETY: as above.
        let memory = unsafe { instance.get_physical_device_memory_properties(raw) };
        let (own, host) = (own_memory(&memory), host_memory(&memory));
        let refusal = refusal(instance, raw, of.api_version).or_else(|| {
            (family.is_none() || own.is_none() || host.is_none())
                .then(|| "its driver has no queue or no memory for this".into())
        });
        Self {
            raw,
            vendor: of.vendor_id,
            name,
            slot,
            refusal,
            family: family.map_or(0, |(i, _)| i),
            queues: family.map_or(0, |(_, f)| f.queue_count),
            own: own.unwrap_or(0),
            host: host.unwrap_or(0),
        }
    }
}

/// The type with what is wanted that has the least besides: the rest is what
/// makes it scarce or slow.
fn memory_type(
    all: &vk::PhysicalDeviceMemoryProperties,
    wanted: vk::MemoryPropertyFlags,
) -> Option<u32> {
    (0u32..)
        .zip(all.memory_types_as_slice())
        .filter(|(_, t)| t.property_flags.contains(wanted))
        .min_by_key(|(_, t)| t.property_flags.as_raw().count_ones())
        .map(|(i, _)| i)
}

fn own_memory(all: &vk::PhysicalDeviceMemoryProperties) -> Option<u32> {
    memory_type(all, vk::MemoryPropertyFlags::DEVICE_LOCAL)
}

/// The host's memory, cached if there is such: what the card writes there is
/// read by the CPU, and reads that are not cached take a hundred times as long.
fn host_memory(all: &vk::PhysicalDeviceMemoryProperties) -> Option<u32> {
    let seen = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    memory_type(all, seen | vk::MemoryPropertyFlags::HOST_CACHED).or_else(|| memory_type(all, seen))
}

/// Why a card cannot run the kernels, if it cannot.
fn refusal(instance: &ash::Instance, raw: vk::PhysicalDevice, version: u32) -> Option<String> {
    if version < vk::API_VERSION_1_2 {
        return Some(format!(
            "its driver has Vulkan {}.{}, and the kernels need 1.2",
            vk::api_version_major(version),
            vk::api_version_minor(version)
        ));
    }
    let mut v11 = vk::PhysicalDeviceVulkan11Features::default();
    let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut has = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut v11)
        .push_next(&mut v12);
    // SAFETY: a card of this instance, and structs that Vulkan 1.2 knows.
    unsafe { instance.get_physical_device_features2(raw, &mut has) };
    let basic = has.features;
    let missing: Vec<&str> = [
        (basic.shader_int64, "shaderInt64"),
        (basic.shader_int16, "shaderInt16"),
        (v11.storage_buffer16_bit_access, "storageBuffer16BitAccess"),
        (v12.shader_int8, "shaderInt8"),
        (v12.storage_buffer8_bit_access, "storageBuffer8BitAccess"),
        (v12.buffer_device_address, "bufferDeviceAddress"),
        (v12.timeline_semaphore, "timelineSemaphore"),
    ]
    .into_iter()
    .filter(|&(on, _)| on == vk::FALSE)
    .map(|(_, name)| name)
    .collect();
    (!missing.is_empty()).then(|| format!("it lacks {}", missing.join(", ")))
}

/// Vulkan's numbers for a card, one for each driver that can run it: by its
/// slot, or for want of one by its place among its vendor's.
fn ordinals(gpu: &GpuDevice) -> Result<Vec<u32>> {
    let vulkan = vulkan()?;
    let pci = &gpu.host_pci_address;
    let (vendor, who) = match gpu.vendor {
        GpuVendor::Nvidia => (NVIDIA, "NVIDIA"),
        GpuVendor::Amd => (AMD, "AMD"),
        GpuVendor::Intel => (INTEL, "Intel"),
        #[allow(unreachable_patterns, reason = "if there are more one day")]
        _ => (0, "this"),
    };
    let any = env_is_on("RIVET_VULKAN_ANY");
    let ours = |c: &Card| any || c.vendor == vendor;
    let mut refusals = Vec::new();
    let mut found = Vec::new();
    let mut before = 0;
    for (i, card) in (0u32..).zip(&vulkan.cards) {
        if !ours(card) {
            continue;
        }
        let here = match &card.slot {
            Some(at) if !pci.is_empty() => gpu::cards::same_slot(at, pci),
            _ => before == gpu.vendor_index,
        };
        before += 1;
        match &card.refusal {
            _ if !here => {}
            Some(why) => refusals.push(format!("{}: {why}", card.name)),
            None => found.push(i),
        }
    }
    if !found.is_empty() {
        return Ok(found);
    }
    if !refusals.is_empty() {
        anyhow::bail!(
            "Vulkan cannot run the kernels on the {who} GPU at {pci}: {}",
            refusals.join("; ")
        );
    }
    let has: Vec<_> = vulkan.cards.iter().map(|c| c.name.as_str()).collect();
    anyhow::bail!(
        "Vulkan does not know the {who} GPU at {pci}, only {has:?} (is its driver installed, and \
         may this process open /dev/dri/renderD*?)"
    )
}

/// What a `CUcontext` points to.
struct VkContext {
    device: ash::Device,
    card: &'static Card,
    /// A queue takes one list at a time. The streams share them.
    queues: Vec<Mutex<vk::Queue>>,
    next_queue: AtomicUsize,
    layout: vk::PipelineLayout,
    /// The card's buffers, by their addresses.
    own: Mutex<Own>,
    /// The host's buffers, by where they are mapped.
    host: Mutex<Pieces>,
    /// Every byte value four times over, for a fill that is not of whole words.
    bytes: Piece,
}

/// A buffer with memory of its own.
#[derive(Clone, Copy)]
struct Piece {
    at: u64,
    len: u64,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
}

/// Buffers by their addresses.
#[derive(Default)]
struct Pieces(BTreeMap<u64, Piece>);

impl Pieces {
    /// The buffer that has `len` bytes from an address, and where in it.
    fn find(&self, at: u64, len: usize) -> Option<(vk::Buffer, u64)> {
        let (_, p) = self.0.range(..=at).next_back()?;
        let offset = at - p.at;
        (offset + len as u64 <= p.len).then_some((p.buffer, offset))
    }
}

/// The card's buffers, of which some are shared.
#[derive(Default)]
struct Own {
    pieces: Pieces,
    /// The shared ones by their addresses, with what is free in each: how much,
    /// by where in it.
    shared: BTreeMap<u64, BTreeMap<u64, u64>>,
    /// The parts of them that are in use, with their lengths.
    parts: HashMap<u64, u64>,
}

impl Own {
    /// Memory of `len` bytes: a part of a shared buffer if it is small. `more`
    /// makes a buffer.
    fn take(&mut self, len: u64, more: impl Fn(u64) -> Did<Piece>) -> Did<u64> {
        let len = len.max(1).next_multiple_of(PART);
        if len <= SMALL {
            if let Some(at) = self.part(len) {
                return Ok(at);
            }
            // On a card that is nearly full a small one may still fit.
            if let Ok(made) = more(SHARED) {
                self.shared.insert(made.at, BTreeMap::from([(0, made.len)]));
                self.pieces.0.insert(made.at, made);
                return self.part(len).ok_or(FAILED);
            }
        }
        let made = more(len)?;
        self.pieces.0.insert(made.at, made);
        Ok(made.at)
    }

    fn part(&mut self, len: u64) -> Option<u64> {
        for (&at, free) in &mut self.shared {
            let first = free.iter().find(|&(_, &has)| has >= len);
            if let Some((&from, &has)) = first {
                free.remove(&from);
                if has > len {
                    free.insert(from + len, has - len);
                }
                self.parts.insert(at + from, len);
                return Some(at + from);
            }
        }
        None
    }

    /// Takes memory back. The answer is a buffer that is to go, if one is.
    fn give_back(&mut self, p: u64) -> Did<Option<Piece>> {
        let Some(mut len) = self.parts.remove(&p) else {
            return self.pieces.0.remove(&p).map(Some).ok_or(FAILED);
        };
        let (&at, free) = self.shared.range_mut(..=p).next_back().ok_or(FAILED)?;
        let mut from = p - at;
        if let Some(after) = free.remove(&(from + len)) {
            len += after;
        }
        if let Some((&before, &has)) = free.range(..from).next_back()
            && before + has == from
        {
            free.remove(&before);
            (from, len) = (before, len + has);
        }
        free.insert(from, len);
        // One that is empty stays, for the next stream; a second goes.
        let empty = |free: &BTreeMap<u64, u64>| free.get(&0).is_some_and(|&has| has >= SHARED);
        if empty(free) && self.shared.values().filter(|f| empty(f)).count() > 1 {
            self.shared.remove(&at);
            return Ok(self.pieces.0.remove(&at));
        }
        Ok(None)
    }
}

/// What a `CUmodule` points to.
struct Module {
    shaders: HashMap<CString, Vec<u32>>,
    /// By name, for every stream on the card.
    kernels: Mutex<HashMap<CString, vk::Pipeline>>,
}

/// What a `CUstream` points to.
struct Stream {
    queue: usize,
    pool: vk::CommandPool,
    done: Arc<Timeline>,
    work: Mutex<Work>,
}

/// The number that a stream's semaphore has reached is that of the last list
/// the card is through with. An event may outlive the stream, and then keeps it.
struct Timeline {
    raw: vk::Semaphore,
    device: ash::Device,
}

impl Drop for Timeline {
    fn drop(&mut self) {
        // SAFETY: the stream has waited for its work, and no event has it. The
        // device is there: a context outlives its streams and events.
        unsafe { self.device.destroy_semaphore(self.raw, None) };
    }
}

#[derive(Default)]
struct Work {
    /// The list being written, and how many commands are in it.
    writing: Option<(vk::CommandBuffer, u32)>,
    /// The lists the card has, with their numbers.
    given: VecDeque<(u64, vk::CommandBuffer)>,
    /// The number of the last list given.
    last: u64,
}

/// What a `CUevent` points to.
#[derive(Default)]
struct Mark(Mutex<Option<(Arc<Timeline>, u64)>>);

thread_local! {
    /// The contexts made current on this thread, the last one in force.
    static CURRENT: RefCell<Vec<*const VkContext>> = const { RefCell::new(Vec::new()) };
}

fn locked<T: ?Sized>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

type Did<T = ()> = std::result::Result<T, vk::Result>;

/// Runs `f` with the thread's current context.
fn with(f: impl FnOnce(&VkContext) -> Did) -> CUresult {
    let current = CURRENT.with_borrow(|c| c.last().copied());
    // SAFETY: the device keeps a context alive while it is current.
    result(current.map_or(Err(FAILED), |ctx| f(unsafe { &*ctx })))
}

/// A result of Vulkan's as the table's.
fn result(did: Did) -> CUresult {
    match did {
        Ok(()) => 0,
        // As many buffers as there can be is a card that is full, too.
        Err(
            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
            | vk::Result::ERROR_OUT_OF_HOST_MEMORY
            | vk::Result::ERROR_TOO_MANY_OBJECTS,
        ) => OUT_OF_MEMORY,
        Err(vk::Result::NOT_READY) => NOT_READY,
        Err(e) => 1000 - e.as_raw(),
    }
}

unsafe extern "C" fn error_name(rc: CUresult, name: *mut *const c_char) -> CUresult {
    let of = match rc {
        OUT_OF_MEMORY => c"out of memory",
        NOT_READY => c"not ready",
        _ => match vk::Result::from_raw(1000 - rc) {
            vk::Result::ERROR_DEVICE_LOST => {
                c"VK_ERROR_DEVICE_LOST: the driver has reset the card, or this process' part of it"
            }
            FAILED => c"VK_ERROR_INITIALIZATION_FAILED",
            vk::Result::ERROR_FEATURE_NOT_PRESENT => c"VK_ERROR_FEATURE_NOT_PRESENT",
            vk::Result::ERROR_MEMORY_MAP_FAILED => c"VK_ERROR_MEMORY_MAP_FAILED",
            vk::Result::ERROR_UNKNOWN => c"VK_ERROR_UNKNOWN",
            _ => c"an error of Vulkan's, less 1000",
        },
    };
    // SAFETY: the caller's variable.
    unsafe { *name = of.as_ptr() };
    0
}

/// The table. The library is kept by this crate.
fn api() -> Result<Opened> {
    vulkan()?;
    let api = Api {
        runtime: "Vulkan",
        call: |what| match what.strip_prefix("cu") {
            Some(call) => format!("Vulkan, for {call},"),
            None => what.into(),
        },
        free_all: None,
        init,
        device_get,
        ctx_create,
        ctx_destroy,
        ctx_push,
        ctx_pop,
        module_load,
        module_unload,
        module_function,
        func_attribute,
        stream_create,
        stream_destroy,
        stream_sync,
        event_create,
        event_destroy,
        event_record,
        event_query,
        event_sync,
        mem_alloc,
        mem_free,
        host_alloc,
        host_free,
        copy_htod,
        copy_dtoh,
        memset,
        launch,
        error_name,
    };
    Ok((api, None))
}

unsafe extern "C" fn init(_: c_uint) -> CUresult {
    0
}

unsafe extern "C" fn device_get(d: *mut CUdevice, i: c_int) -> CUresult {
    let card = vulkan().ok().and_then(|v| v.cards.get(i as usize));
    match card {
        Some(c) if c.refusal.is_none() => {
            // SAFETY: the caller's variable.
            unsafe { *d = i };
            0
        }
        _ => result(Err(FAILED)),
    }
}

unsafe extern "C" fn ctx_create(ctx: *mut CUcontext, _: c_uint, d: CUdevice) -> CUresult {
    let Ok(vulkan) = vulkan() else {
        return result(Err(FAILED));
    };
    let Some(card) = vulkan.cards.get(d as usize) else {
        return result(Err(FAILED));
    };
    // SAFETY: a card of this instance's, without a refusal.
    result(unsafe { VkContext::on(vulkan, card) }.map(|made| {
        let made = Box::into_raw(Box::new(made));
        CURRENT.with_borrow_mut(|c| c.push(made));
        // SAFETY: the caller's variable.
        unsafe { *ctx = made.cast() };
        tracing::debug!(card = %card.name, queues = card.queues, "Vulkan device");
    }))
}

impl VkContext {
    unsafe fn on(vulkan: &Vulkan, card: &'static Card) -> Did<Self> {
        let priorities = vec![1.0; card.queues.min(4) as usize];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(card.family)
            .queue_priorities(&priorities)];
        let mut v11 =
            vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default()
            .shader_int8(true)
            .storage_buffer8_bit_access(true)
            .buffer_device_address(true)
            .timeline_semaphore(true);
        let basic = vk::PhysicalDeviceFeatures::default()
            .shader_int64(true)
            .shader_int16(true);
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_features(&basic)
            .push_next(&mut v11)
            .push_next(&mut v12);
        // SAFETY: what is asked for the card has (`refusal`).
        let device = unsafe { vulkan.instance.create_device(card.raw, &info, None) }?;
        let given = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(size_of::<Given>() as u32)];
        let info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&given);
        // SAFETY: the device is new, and what is made is this context's.
        unsafe {
            let queues = (0..card.queues.min(4))
                .map(|i| Mutex::new(device.get_device_queue(card.family, i)))
                .collect();
            let made = device
                .create_pipeline_layout(&info, None)
                .and_then(|layout| match piece(&device, card.host, 1024, true) {
                    Ok(bytes) => Ok((layout, bytes)),
                    Err(e) => {
                        device.destroy_pipeline_layout(layout, None);
                        Err(e)
                    }
                });
            let (layout, bytes) = match made {
                Ok(made) => made,
                Err(e) => {
                    device.destroy_device(None);
                    return Err(e);
                }
            };
            let at = bytes.at as *mut u8;
            for i in 0..1024 {
                at.add(i).write((i / 4) as u8);
            }
            Ok(Self {
                device,
                card,
                queues,
                next_queue: AtomicUsize::new(0),
                layout,
                own: Mutex::default(),
                host: Mutex::default(),
                bytes,
            })
        }
    }

    /// Adds a command to a stream, to begin when all before it is done.
    unsafe fn add(
        &self,
        s: CUstream,
        command: impl FnOnce(&ash::Device, vk::CommandBuffer),
    ) -> Did {
        // SAFETY: a stream of this context's; its lists are written under the lock.
        unsafe {
            let s = &*s.cast::<Stream>();
            let mut work = locked(&s.work);
            let (list, commands) = match work.writing {
                Some(w) => w,
                None => (self.a_list(s, &mut work)?, 0),
            };
            work.writing = Some((list, commands + 1));
            let any = vk::AccessFlags::SHADER_READ
                | vk::AccessFlags::SHADER_WRITE
                | vk::AccessFlags::TRANSFER_READ
                | vk::AccessFlags::TRANSFER_WRITE;
            let stages = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
            self.barrier(list, (stages, any), (stages, any));
            command(&self.device, list);
            if commands + 1 >= COMMANDS {
                self.give(s, &mut work)?;
            }
            Ok(())
        }
    }

    unsafe fn barrier(
        &self,
        list: vk::CommandBuffer,
        before: (vk::PipelineStageFlags, vk::AccessFlags),
        after: (vk::PipelineStageFlags, vk::AccessFlags),
    ) {
        let what = [vk::MemoryBarrier::default()
            .src_access_mask(before.1)
            .dst_access_mask(after.1)];
        let no = vk::DependencyFlags::empty();
        // SAFETY: a list that is being written.
        unsafe {
            self.device
                .cmd_pipeline_barrier(list, before.0, after.0, no, &what, &[], &[]);
        }
    }

    /// An empty list, being written: one that the card is through with, or a new one.
    unsafe fn a_list(&self, s: &Stream, work: &mut Work) -> Did<vk::CommandBuffer> {
        // SAFETY: the stream's own, and not in use once its number is reached.
        unsafe {
            let reached = self.device.get_semaphore_counter_value(s.done.raw)?;
            let list = match work.given.front() {
                Some(&(number, list)) if number <= reached => {
                    work.given.pop_front();
                    list
                }
                _ => {
                    let info = vk::CommandBufferAllocateInfo::default()
                        .command_pool(s.pool)
                        .command_buffer_count(1);
                    self.device.allocate_command_buffers(&info)?[0]
                }
            };
            let info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device.begin_command_buffer(list, &info)?;
            Ok(list)
        }
    }

    /// Hands the card what has been written, and says which number means that it
    /// is done.
    unsafe fn give(&self, s: &Stream, work: &mut Work) -> Did<u64> {
        let Some((list, _)) = work.writing.take() else {
            return Ok(work.last);
        };
        // SAFETY: the stream's own list, given once.
        unsafe {
            // What was copied to the host is to be there for it.
            self.barrier(
                list,
                (
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                ),
                (vk::PipelineStageFlags::HOST, vk::AccessFlags::HOST_READ),
            );
            self.device.end_command_buffer(list)?;
            let number = [work.last + 1];
            let mut numbers =
                vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&number);
            let (lists, done) = ([list], [s.done.raw]);
            let info = [vk::SubmitInfo::default()
                .command_buffers(&lists)
                .signal_semaphores(&done)
                .push_next(&mut numbers)];
            let queue = locked(&self.queues[s.queue]);
            self.device.queue_submit(*queue, &info, vk::Fence::null())?;
            work.last += 1;
            work.given.push_back((work.last, list));
            Ok(work.last)
        }
    }

    /// Waits for a stream's semaphore to reach a number.
    unsafe fn wait(&self, done: &Timeline, number: u64) -> Did {
        let (which, numbers) = ([done.raw], [number]);
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&which)
            .values(&numbers);
        // SAFETY: a live semaphore of this device's.
        unsafe { self.device.wait_semaphores(&info, u64::MAX) }
    }

    unsafe fn copy(
        &self,
        s: CUstream,
        from: (vk::Buffer, u64),
        to: (vk::Buffer, u64),
        len: usize,
    ) -> Did {
        let part = [vk::BufferCopy {
            src_offset: from.1,
            dst_offset: to.1,
            size: len as u64,
        }];
        // SAFETY: the caller has found the buffers by addresses that they have.
        unsafe {
            self.add(s, |device, list| {
                device.cmd_copy_buffer(list, from.0, to.0, &part);
            })
        }
    }
}

/// A buffer of a type of memory. If `mapped`, its address is the host's.
unsafe fn piece(device: &ash::Device, kind: u32, len: u64, mapped: bool) -> Did<Piece> {
    let mut usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
    let mut flags = vk::MemoryAllocateFlagsInfo::default();
    if !mapped {
        usage |= vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        flags = flags.flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    }
    // Whole words, for the fills.
    let len = len.max(4).next_multiple_of(4);
    let info = vk::BufferCreateInfo::default().size(len).usage(usage);
    // SAFETY: the buffer is new, and gone again if it gets no memory.
    unsafe {
        let buffer = device.create_buffer(&info, None)?;
        let mut memory = || {
            let needs = device.get_buffer_memory_requirements(buffer);
            if needs.memory_type_bits & (1 << kind) == 0 {
                return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
            }
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(needs.size)
                .memory_type_index(kind)
                .push_next(&mut flags);
            device.allocate_memory(&info, None)
        };
        let memory = match memory() {
            Ok(memory) => memory,
            Err(e) => {
                device.destroy_buffer(buffer, None);
                return Err(e);
            }
        };
        let at = device.bind_buffer_memory(buffer, memory, 0).and_then(|()| {
            if mapped {
                let all = vk::WHOLE_SIZE;
                let no = vk::MemoryMapFlags::empty();
                return device.map_memory(memory, 0, all, no).map(|p| p as u64);
            }
            let info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
            Ok(device.get_buffer_device_address(&info))
        });
        match at {
            Ok(at) => Ok(Piece {
                at,
                len,
                buffer,
                memory,
            }),
            Err(e) => {
                device.destroy_buffer(buffer, None);
                device.free_memory(memory, None);
                Err(e)
            }
        }
    }
}

unsafe fn drop_piece(device: &ash::Device, p: Piece) {
    // SAFETY: the caller's word that nothing uses it. (Freeing unmaps.)
    unsafe {
        device.destroy_buffer(p.buffer, None);
        device.free_memory(p.memory, None);
    }
}

unsafe extern "C" fn ctx_destroy(ctx: CUcontext) -> CUresult {
    // SAFETY: made by `ctx_create`, and no longer used.
    unsafe {
        let mut ctx = Box::from_raw(ctx.cast::<VkContext>());
        let idle = ctx.device.device_wait_idle();
        let own = std::mem::take(ctx.own.get_mut().unwrap_or_else(|p| p.into_inner()));
        let host = std::mem::take(ctx.host.get_mut().unwrap_or_else(|p| p.into_inner()));
        for p in own.pieces.0.into_values().chain(host.0.into_values()) {
            drop_piece(&ctx.device, p);
        }
        drop_piece(&ctx.device, ctx.bytes);
        ctx.device.destroy_pipeline_layout(ctx.layout, None);
        ctx.device.destroy_device(None);
        result(idle)
    }
}

unsafe extern "C" fn ctx_push(ctx: CUcontext) -> CUresult {
    CURRENT.with_borrow_mut(|c| c.push(ctx.cast_const().cast()));
    0
}

unsafe extern "C" fn ctx_pop(_: *mut CUcontext) -> CUresult {
    CURRENT.with_borrow_mut(|c| c.pop());
    0
}

/// `image` is a length, eight bytes, and then as many of shaders: for each, the
/// length of its name and the name, the number of its words and the words.
unsafe extern "C" fn module_load(
    module: *mut CUmodule,
    image: *const c_void,
    _: c_uint,
    _: *mut c_int,
    _: *mut *mut c_void,
) -> CUresult {
    // SAFETY: as described above; `image()` made it.
    let image = unsafe {
        let len = image.cast::<u64>().read_unaligned() as usize;
        std::slice::from_raw_parts(image.cast::<u8>().add(8), len)
    };
    let Some(shaders) = shaders(image) else {
        return result(Err(FAILED));
    };
    let made = Module {
        shaders,
        kernels: Mutex::default(),
    };
    // SAFETY: the caller's variable.
    unsafe { *module = Box::into_raw(Box::new(made)).cast() };
    0
}

/// Takes the shaders apart.
fn shaders(mut image: &[u8]) -> Option<HashMap<CString, Vec<u32>>> {
    fn part<'a>(image: &mut &'a [u8], unit: usize) -> Option<&'a [u8]> {
        let (len, rest) = image.split_first_chunk::<4>()?;
        let len = (u32::from_le_bytes(*len) as usize).checked_mul(unit)?;
        let (here, rest) = rest.split_at_checked(len)?;
        *image = rest;
        Some(here)
    }
    let mut found = HashMap::new();
    while !image.is_empty() {
        let name = CString::new(part(&mut image, 1)?).ok()?;
        let words = part(&mut image, 4)?.as_chunks::<4>().0;
        found.insert(name, words.iter().map(|w| u32::from_le_bytes(*w)).collect());
    }
    Some(found)
}

unsafe extern "C" fn module_unload(m: CUmodule) -> CUresult {
    with(|ctx| {
        // SAFETY: made by `module_load`; no stream is left that runs its kernels.
        unsafe {
            let m = Box::from_raw(m.cast::<Module>());
            for &pipeline in locked(&m.kernels).values() {
                ctx.device.destroy_pipeline(pipeline, None);
            }
        }
        Ok(())
    })
}

/// Runs `f` with a stack that is deep enough for a compiler: some recurse over the
/// code they compile, inside our call, and a worker thread's 2 MiB are little for
/// the encoders' kernels.
fn on_a_deep_stack<T: Send>(f: impl FnOnce() -> Did<T> + Send) -> Did<T> {
    std::thread::scope(|scope| {
        let run = std::thread::Builder::new()
            .name("vulkan-build".into())
            .stack_size(256 << 20)
            .spawn_scoped(scope, f);
        let full = vk::Result::ERROR_OUT_OF_HOST_MEMORY;
        run.map_or(Err(full), |t| t.join().unwrap_or(Err(full)))
    })
}

unsafe extern "C" fn module_function(
    f: *mut CUfunction,
    m: CUmodule,
    name: *const c_char,
) -> CUresult {
    with(|ctx| {
        // SAFETY: a module of this context's, and a name that ends.
        let (m, name) = unsafe { (&*m.cast::<Module>(), CStr::from_ptr(name)) };
        let mut kernels = locked(&m.kernels);
        let pipeline = if let Some(&made) = kernels.get(name) {
            made
        } else {
            let words = m.shaders.get(name).ok_or(FAILED)?;
            let start = std::time::Instant::now();
            // SAFETY: a shader that `spirv-val` has passed, for a card with the
            // features it needs.
            let made = on_a_deep_stack(|| unsafe { ctx.compile(words) })?;
            let ms = start.elapsed().as_millis() as u64;
            tracing::debug!(kernel = ?name, ms, "Vulkan pipeline");
            kernels.insert(name.to_owned(), made);
            made
        };
        // SAFETY: the caller's variable. A handle is as wide as a pointer.
        unsafe { *f = vk::Handle::as_raw(pipeline) as CUfunction };
        Ok(())
    })
}

impl VkContext {
    unsafe fn compile(&self, words: &[u32]) -> Did<vk::Pipeline> {
        let info = vk::ShaderModuleCreateInfo::default().code(words);
        // SAFETY: the caller's word on the shader; the module is only needed
        // while the pipeline is made.
        unsafe {
            let shader = self.device.create_shader_module(&info, None)?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(shader)
                .name(c"main");
            let info = [vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(self.layout)];
            let none = vk::PipelineCache::null();
            let made = self.device.create_compute_pipelines(none, &info, None);
            self.device.destroy_shader_module(shader, None);
            made.map(|all| all[0]).map_err(|(_, e)| e)
        }
    }
}

unsafe extern "C" fn func_attribute(v: *mut c_int, what: c_int, _: CUfunction) -> CUresult {
    if what != FUNC_MAX_THREADS_PER_BLOCK {
        return result(Err(FAILED));
    }
    // SAFETY: the caller's variable.
    unsafe { *v = GROUP as c_int };
    0
}

unsafe extern "C" fn stream_create(s: *mut CUstream, _: c_uint) -> CUresult {
    with(|ctx| {
        let info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(ctx.card.family)
            .flags(
                vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER
                    | vk::CommandPoolCreateFlags::TRANSIENT,
            );
        let mut kind = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let semaphore = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
        // SAFETY: a live device; the variable is the caller's.
        unsafe {
            let done = Arc::new(Timeline {
                raw: ctx.device.create_semaphore(&semaphore, None)?,
                device: ctx.device.clone(),
            });
            let made = Stream {
                queue: ctx.next_queue.fetch_add(1, Ordering::Relaxed) % ctx.queues.len(),
                pool: ctx.device.create_command_pool(&info, None)?,
                done,
                work: Mutex::default(),
            };
            *s = Box::into_raw(Box::new(made)).cast();
        }
        Ok(())
    })
}

unsafe extern "C" fn stream_destroy(s: CUstream) -> CUresult {
    with(|ctx| {
        // SAFETY: made by `stream_create`, and the caller's last use of it.
        unsafe {
            let s = Box::from_raw(s.cast::<Stream>());
            let last = locked(&s.work).last;
            // What is still being written goes with the pool.
            let waited = ctx.wait(&s.done, last);
            ctx.device.destroy_command_pool(s.pool, None);
            waited
        }
    })
}

unsafe extern "C" fn stream_sync(s: CUstream) -> CUresult {
    // SAFETY: a stream of the current context's.
    with(|ctx| unsafe {
        let s = &*s.cast::<Stream>();
        let last = ctx.give(s, &mut locked(&s.work))?;
        ctx.wait(&s.done, last)
    })
}

unsafe extern "C" fn event_create(e: *mut CUevent, _: c_uint) -> CUresult {
    // SAFETY: the caller's variable.
    unsafe { *e = Box::into_raw(Box::new(Mark::default())).cast() };
    0
}

unsafe extern "C" fn event_destroy(e: CUevent) -> CUresult {
    // SAFETY: made by `event_create`.
    drop(unsafe { Box::from_raw(e.cast::<Mark>()) });
    0
}

unsafe extern "C" fn event_record(e: CUevent, s: CUstream) -> CUresult {
    // SAFETY: an event and a stream of the current context's.
    with(|ctx| unsafe {
        let s = &*s.cast::<Stream>();
        // Someone will ask about it, so the card is to have all that is before it.
        let number = ctx.give(s, &mut locked(&s.work))?;
        *locked(&(*e.cast::<Mark>()).0) = Some((s.done.clone(), number));
        Ok(())
    })
}

/// What an event waits for. One that was never recorded is there.
unsafe fn awaited(e: CUevent) -> Option<(Arc<Timeline>, u64)> {
    // SAFETY: the caller's word that it is an event.
    locked(unsafe { &(*e.cast::<Mark>()).0 }).clone()
}

unsafe extern "C" fn event_query(e: CUevent) -> CUresult {
    // SAFETY: an event of the current context's.
    with(|ctx| unsafe {
        let Some((done, number)) = awaited(e) else {
            return Ok(());
        };
        let reached = ctx.device.get_semaphore_counter_value(done.raw)?;
        if reached < number {
            return Err(vk::Result::NOT_READY);
        }
        Ok(())
    })
}

unsafe extern "C" fn event_sync(e: CUevent) -> CUresult {
    // SAFETY: an event of the current context's.
    with(|ctx| unsafe {
        match awaited(e) {
            Some((done, number)) => ctx.wait(&done, number),
            None => Ok(()),
        }
    })
}

unsafe extern "C" fn mem_alloc(p: *mut CUdeviceptr, len: usize) -> CUresult {
    // SAFETY: the variable is the caller's.
    with(|ctx| unsafe {
        let more = |len| piece(&ctx.device, ctx.card.own, len, false);
        *p = locked(&ctx.own).take(len as u64, more)?;
        Ok(())
    })
}

unsafe extern "C" fn mem_free(p: CUdeviceptr) -> CUresult {
    with(|ctx| {
        if let Some(piece) = locked(&ctx.own).give_back(p)? {
            // SAFETY: the caller has waited for what used it.
            unsafe { drop_piece(&ctx.device, piece) };
        }
        Ok(())
    })
}

unsafe extern "C" fn host_alloc(p: *mut *mut c_void, len: usize, _: c_uint) -> CUresult {
    // SAFETY: the variable is the caller's.
    with(|ctx| unsafe {
        let made = piece(&ctx.device, ctx.card.host, len as u64, true)?;
        locked(&ctx.host).0.insert(made.at, made);
        *p = made.at as *mut c_void;
        Ok(())
    })
}

unsafe extern "C" fn host_free(p: *mut c_void) -> CUresult {
    with(|ctx| {
        let piece = locked(&ctx.host).0.remove(&(p as u64)).ok_or(FAILED)?;
        // SAFETY: the caller has waited for what used it.
        unsafe { drop_piece(&ctx.device, piece) };
        Ok(())
    })
}

unsafe extern "C" fn copy_htod(
    dst: CUdeviceptr,
    src: *const c_void,
    len: usize,
    s: CUstream,
) -> CUresult {
    with(|ctx| {
        let from = locked(&ctx.host).find(src as u64, len).ok_or(FAILED)?;
        let to = locked(&ctx.own).pieces.find(dst, len).ok_or(FAILED)?;
        // SAFETY: both hold the bytes, until the stream is through with them.
        unsafe { ctx.copy(s, from, to, len) }
    })
}

unsafe extern "C" fn copy_dtoh(
    dst: *mut c_void,
    src: CUdeviceptr,
    len: usize,
    s: CUstream,
) -> CUresult {
    with(|ctx| {
        let from = locked(&ctx.own).pieces.find(src, len).ok_or(FAILED)?;
        let to = locked(&ctx.host).find(dst as u64, len).ok_or(FAILED)?;
        // SAFETY: as above.
        unsafe { ctx.copy(s, from, to, len) }
    })
}

/// Vulkan fills whole words. What there is before and after them is copied.
unsafe extern "C" fn memset(p: CUdeviceptr, v: c_uchar, len: usize, s: CUstream) -> CUresult {
    with(|ctx| {
        let (buffer, at) = locked(&ctx.own).pieces.find(p, len).ok_or(FAILED)?;
        let end = at + len as u64;
        let words = at.next_multiple_of(4)..end / 4 * 4;
        let bytes = (ctx.bytes.buffer, u64::from(v) * 4);
        // SAFETY: the parts are of the range that was found.
        unsafe {
            if words.is_empty() {
                // Up to six bytes, on either side of a word's beginning.
                let first = (len as u64).min(3);
                ctx.copy(s, bytes, (buffer, at), first as usize)?;
                if first < len as u64 {
                    ctx.copy(s, bytes, (buffer, at + first), len - first as usize)?;
                }
                return Ok(());
            }
            if at < words.start {
                ctx.copy(s, bytes, (buffer, at), (words.start - at) as usize)?;
            }
            if words.end < end {
                ctx.copy(s, bytes, (buffer, words.end), (end - words.end) as usize)?;
            }
            ctx.add(s, |device, list| {
                let value = u32::from_ne_bytes([v; 4]);
                device.cmd_fill_buffer(list, buffer, words.start, words.end - words.start, value);
            })
        }
    })
}

/// The kernels' arguments, as the shaders have them.
#[repr(C)]
#[derive(Clone, Copy)]
struct Given {
    params: u64,
    first: u32,
    count: u32,
}

unsafe extern "C" fn launch(
    f: CUfunction,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    s: CUstream,
    args: *mut *mut c_void,
    _: *mut *mut c_void,
) -> CUresult {
    // SAFETY: the three arguments of every kernel, and a pipeline and a stream of
    // the current context's.
    with(|ctx| unsafe {
        let params = (*args).cast::<u64>().read();
        let mut first = (*args.add(1)).cast::<u32>().read();
        let mut count = (*args.add(2)).cast::<u32>().read();
        let pipeline: vk::Pipeline = vk::Handle::from_raw(f as u64);
        ctx.add(s, |device, list| {
            device.cmd_bind_pipeline(list, vk::PipelineBindPoint::COMPUTE, pipeline);
            // A card takes only so many groups at once. The items of one launch do
            // not depend on each other, so the parts need no order.
            while count > 0 {
                let now = count.min(GROUP * GROUPS);
                let given = Given {
                    params,
                    first,
                    count: now,
                };
                let bytes =
                    std::slice::from_raw_parts((&raw const given).cast::<u8>(), size_of::<Given>());
                let stage = vk::ShaderStageFlags::COMPUTE;
                device.cmd_push_constants(list, ctx.layout, stage, 0, bytes);
                // (The items beyond `count` in the last group do nothing.)
                device.cmd_dispatch(list, now.div_ceil(GROUP), 1, 1);
                first += now;
                count -= now;
            }
        })
    })
}

#[cfg(test)]
mod tests;
