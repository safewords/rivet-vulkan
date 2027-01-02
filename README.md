# rivet-vulkan

Runs [rivet's kernels](https://github.com/safewords/rivet-kernels) on any card
through Vulkan. Imported as `vulkan`.

It is one `gpu::driver::Driver`: how to load Vulkan, how the cards are found, and
which form of the kernels they take. The rest (memory, copies, launches) is
`gpu::driver::ComputeDevice` in
[rivet-gpu](https://github.com/safewords/rivet-gpu), the same for every driver.

Every maker's graphics driver has Vulkan, so this needs none of CUDA, ROCm or
OpenCL. It needs a loader (`libvulkan1`) and the card's driver at run time, and
nothing at build time.

| Card | Driver | |
|---|---|---|
| AMD | RADV, of `mesa-vulkan-drivers` | proven on an RX 550 with Mesa 25.2.8 |
| the CPU | lavapipe, of the same package, for tests | proven with Mesa 25.2.8 |
| Intel | ANV, of the same package | not run yet |
| NVIDIA | NVIDIA's own | not run yet |

Proven means that all six sets of kernels give what they give on the CPU, bit for
bit, and that Khronos's validation layer has nothing to say against it, its
checks of synchronisation included.

## What a card needs

Vulkan 1.2 with `shaderInt8`, `shaderInt16`, `shaderInt64`,
`storageBuffer8BitAccess`, `storageBuffer16BitAccess`, `bufferDeviceAddress` and
`timelineSemaphore`. A card that lacks one is refused, and the error names it.
On Linux the process must be able to open the card's `/dev/dri/renderD*`.

## Tests

`cargo test` runs on the first card that Vulkan has, and skips what needs one if
there is none. `RIVET_VULKAN_ANY=1` lets it take any device, the CPU too, and
`RIVET_REQUIRE_CARD=1` makes it fail without one. The codecs are tested in
rivet-codec: `RIVET_COMPUTE=vulkan cargo test --test card_decode` and the like.

A driver compiles a kernel when it is first used, and most keep the result on
disk: about ten seconds for all of them on that RX 550, once.

## Committing

Formatting, clippy (with its pedantic lints) and the tests are checked before
a commit, so that what is pushed has passed them. Turn the hook on once in
each clone:

```sh
git config core.hooksPath .githooks
```

It runs the commands in [`.githooks/checks`](.githooks/checks) when a commit
stages something they could judge, and refuses the commit at the first that
fails.

## Licence

See [LICENSE.md](LICENSE.md) and [NOTICE](NOTICE).
