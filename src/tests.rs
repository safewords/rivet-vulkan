use super::*;

/// Buffers that nobody makes: addresses from `next` on, 64 KiB apart.
fn buffers(next: &std::cell::Cell<u64>) -> impl Fn(u64) -> Did<Piece> {
    |len| {
        let at = next.get();
        next.set((at + len).next_multiple_of(1 << 16) + (1 << 16));
        Ok(Piece {
            at,
            len,
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
        })
    }
}

#[test]
fn small_buffers_share_one_and_do_not_overlap() {
    let next = std::cell::Cell::new(1 << 20);
    let more = buffers(&next);
    let mut own = Own::default();
    let mut have: Vec<(u64, u64)> = Vec::new();
    let mut seed = 1u32;
    let mut random = |n: u32| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) % n
    };
    for _ in 0..5000 {
        if random(5) < 3 || have.is_empty() {
            let len = u64::from(random(300_000) + 1);
            let at = own.take(len, &more).unwrap();
            assert_eq!(at % PART, 0);
            assert!(
                have.iter().all(|&(a, n)| at + len <= a || a + n <= at),
                "{at:#x} is in use"
            );
            assert!(own.pieces.find(at, len as usize).is_some());
            have.push((at, len));
        } else {
            let (at, _) = have.swap_remove(random(have.len() as u32) as usize);
            own.give_back(at).unwrap();
        }
    }
    assert!(own.pieces.0.len() * 10 < have.len(), "they are shared");
    for (at, _) in have {
        own.give_back(at).unwrap();
    }
    // All is one part again, and one empty buffer stays.
    assert_eq!(own.pieces.0.len(), 1);
    let free: Vec<_> = own.shared.values().flatten().collect();
    assert_eq!(free, [(&0, &SHARED)]);
}

#[test]
fn a_large_buffer_is_its_own() {
    let next = std::cell::Cell::new(1 << 20);
    let mut own = Own::default();
    let at = own.take(SMALL + 1, buffers(&next)).unwrap();
    assert!(own.shared.is_empty());
    assert!(own.pieces.find(at + SMALL, 1).is_some());
    assert!(own.pieces.find(at + SMALL, 1024).is_none(), "past its end");
    assert!(own.pieces.find(at - 1, 1).is_none());
    assert!(own.give_back(at).unwrap().is_some());
    assert!(own.give_back(at).is_err(), "given back twice");
}

#[test]
fn a_full_card_is_out_of_memory() {
    let full = |_| Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
    let rc = result(Own::default().take(100, full).map(|_| ()));
    assert_eq!(rc, OUT_OF_MEMORY);
    let many = result(Err(vk::Result::ERROR_TOO_MANY_OBJECTS));
    assert_eq!(many, OUT_OF_MEMORY);
}

#[test]
fn the_shaders_come_apart() {
    for name in kernels::NAMES {
        let raw = kernels::vulkan(name).unwrap();
        let all = shaders(&raw).unwrap();
        assert!(all.len() >= 8, "{name}: {}", all.len());
        assert!(shaders(&raw[..raw.len() - 1]).is_none(), "cut short");
        for (kernel, words) in all {
            assert_eq!(words[0], 0x0723_0203, "{kernel:?}");
        }
    }
}

/// `LocalSize` of every shader is what the launches count on.
#[test]
fn a_group_is_as_large_as_the_shaders_say() {
    const EXECUTION_MODE: u32 = 16;
    const LOCAL_SIZE: u32 = 17;
    for name in kernels::NAMES {
        for (kernel, words) in shaders(&kernels::vulkan(name).unwrap()).unwrap() {
            let mut at = 5;
            let size = loop {
                let of = &words[at..at + (words[at] >> 16) as usize];
                if of[0] & 0xFFFF == EXECUTION_MODE && of[2] == LOCAL_SIZE {
                    break of[3..].to_vec();
                }
                at += of.len();
            };
            assert_eq!(size, [GROUP, 1, 1], "{kernel:?}");
        }
    }
}

/// What the host's memory is, of the types an RX 550 has with a small window to
/// its own.
#[test]
fn the_host_reads_cached_memory() {
    use vk::MemoryPropertyFlags as F;
    let seen = F::HOST_VISIBLE | F::HOST_COHERENT;
    let mut all = vk::PhysicalDeviceMemoryProperties::default();
    let types = [
        F::DEVICE_LOCAL | seen,
        F::DEVICE_LOCAL,
        seen,
        seen | F::HOST_CACHED,
    ];
    for (i, flags) in types.into_iter().enumerate() {
        all.memory_types[i].property_flags = flags;
    }
    all.memory_type_count = 4;
    assert_eq!((own_memory(&all), host_memory(&all)), (Some(1), Some(3)));
    all.memory_type_count = 3;
    assert_eq!(host_memory(&all), Some(2));
}

/// The first card Vulkan runs the kernels on, if there is one. Any driver will do
/// with `RIVET_VULKAN_ANY=1`, Mesa's for the CPU too. `RIVET_REQUIRE_CARD=1` makes
/// it a failure if there is none.
fn a_card() -> Option<u32> {
    let found = vulkan().map(|v| v.cards.iter().position(|c| c.refusal.is_none()));
    match found {
        Ok(Some(i)) => Some(i as u32),
        other => {
            let why = other.err().map_or("no card".into(), |e| format!("{e:#}"));
            assert!(std::env::var_os("RIVET_REQUIRE_CARD").is_none(), "{why}");
            eprintln!("skipped: {why}");
            None
        }
    }
}

/// Fills, copies there and back, at every offset within a word.
#[test]
fn a_cards_memory_is_filled_and_copied_to_the_byte() {
    use gpu::driver::ComputeDevice;
    const SIZE: usize = 5000;
    let Some(card) = a_card() else { return };
    let mut device = ComputeDevice::new(&DRIVER, card, "h264").unwrap();
    let at = device.alloc(SIZE).unwrap();
    let mut model = vec![0u8; SIZE];
    let mut seen = vec![1u8; SIZE];
    device.download(at, SIZE, 0, &mut seen).unwrap();
    assert_eq!(seen, model, "new memory is empty");
    let mut value = 0u8;
    for from in 0..9 {
        for len in 0..19 {
            value = value.wrapping_add(37);
            let place = from * 500 + from;
            device.fill(at, SIZE, place + len, len, value).unwrap();
            model[place + len..place + 2 * len].fill(value);
            let data: Vec<u8> = (0..len).map(|i| value ^ i as u8).collect();
            let place = place + 100 + len;
            device.upload(at, SIZE, place, &data).unwrap();
            model[place..place + len].copy_from_slice(&data);
        }
    }
    device.download(at, SIZE, 0, &mut seen).unwrap();
    assert_eq!(seen, model);
    // Copies that are asked for now and fetched later, and memory that is
    // written again in between.
    let first = device.read(at, SIZE, 3, 1001).unwrap();
    device.fill(at, SIZE, 0, SIZE, 9).unwrap();
    let second = device.read(at, SIZE, 4999, 1).unwrap();
    let mut out = vec![0; 1001];
    device.take(first, &mut out).unwrap();
    assert_eq!(out, model[3..1004]);
    while !device.arrived(second).unwrap() {
        std::thread::yield_now();
    }
    device.take(second, &mut out[..1]).unwrap();
    assert_eq!(out[0], 9);
    device.free(at);
}

/// Every kernel compiles for the card there is.
#[test]
fn a_card_takes_every_shader() {
    let Some(card) = a_card() else { return };
    // SAFETY: the calls as the device makes them: a context that is made is
    // current, and what is made in it goes before it.
    unsafe {
        let (mut ctx, mut popped) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(ctx_create(&raw mut ctx, 0, card as c_int), 0);
        for name in kernels::NAMES {
            let image = image(ctx, name).unwrap();
            let mut module = std::ptr::null_mut();
            let none = std::ptr::null_mut();
            let rc = module_load(&raw mut module, image.as_ptr().cast(), 0, none, none.cast());
            assert_eq!(rc, 0, "{name}");
            let kernels: Vec<_> = (*module.cast::<Module>()).shaders.keys().cloned().collect();
            for kernel in kernels {
                let mut f = std::ptr::null_mut();
                let rc = module_function(&raw mut f, module, kernel.as_ptr());
                assert_eq!(rc, 0, "{kernel:?}");
            }
            assert_eq!(module_unload(module), 0);
        }
        ctx_pop(&raw mut popped);
        assert_eq!(ctx_destroy(ctx), 0);
    }
}
