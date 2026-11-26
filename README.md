# libzsnd

`libzsnd` is a standalone, `#![no_std]` (`alloc`-compatible), `#![forbid(unsafe_code)]`
pure-Rust PlayStation 1 **`ZSNDPSX ` / `ZTRK`** audio bank and music sequencer
built directly on top of [`libspu2`](https://github.com/JidouGhost-TL/libspu2-rs).

## Container Layout (`ZSNDPSX `)

Every `.ZSD` bank begins with a 72-byte (`0x48`) little-endian header:

| Offset | Size | Field |
| :--- | :--- | :--- |
| `0x00` | `8` | Magic `"ZSNDPSX "` |
| `0x08` | `4` | `file_size: u32` (total file size in bytes) |
| `0x0C` | `4` | `directory_size: u32` (RAM-resident metadata prefix size) |
| `0x10` | `56` | 7 section descriptors `(count: u32, offset: u32)` |

| Section | Stride | Contents |
| :--- | :--- | :--- |
| `0` | `20` B | Instrument / patch table (sample index, 4.12 pitch scale, volume, signed pan, ADSR, reverb flag) |
| `1` | `12` B | Sample descriptor table (waveform index, base PS1 SPU pitch) |
| `2` | `8` B | Waveform extent table `(offset: u32, size: u32)` into trailing raw SPU-ADPCM data |
| `3` | `4` B ptrs | Optional phrase / announcement table |
| `4` | `16` B | Sequence track table (volume, signed pan, instrument index, keymap index, `ZTRK` offset) |
| `5` | opaque | Reserved section |
| `6` | `4` B ptrs | Keymap / drum-map table (`base_note`, `note_count`, `(instrument, transpose)` pairs) |

Empty 72-byte banks (`count == 0`, all offsets `0x48`), waveform-only banks,
SFX-only banks (`track_count == 0`), and multi-track sequenced banks are all
supported cleanly.

## `ZTRK` Sequence Bytecode

Each track chunk starts with `"ZTRK"`, followed by packed variable-length events.
The first byte of each event encodes:
- **Bits `7..3` (`hdr & 0xF8`)**: 5-bit opcode
- **Bits `2..0` (`hdr & 0x07`)**: timing mode (`0..=7`) encoding optional `u8`/`u32le` delta time and duration (default 1,000 ticks/sec stepped at 60 Hz)

| Opcode | Operands | Semantics |
| :--- | :--- | :--- |
| `0x00` | `note: u8, vel: u8` | Note on (updates running velocity; `note 60` = 0 cents) |
| `0x08` | `note: u8` | Note on reusing track's running velocity |
| `0x10` | `cc: u8, val: u8` | Controller (`0` = expression, `1` = signed pan, `2`/`3` = no-op, `4` = instrument, `5` = keymap) |
| `0x18` | `kind: u8, arg: u8` | Meta / marker (`kind == 1` = End-of-Track / loop) |
| `0x30` | `target: u32le` | Jump / loop to byte offset relative to `ztrk + 4` |
| `0x20`, `0x28`, `0x38`, `0x40` | none | Zero-operand no-op |
| `0xF8` | extended prefix | Extended parameter framing (`real_opcode`, 4 × 2-bit param modes) |

## Hardware-Faithful Playback

- **60 Hz sequencer clock** (`68,266 / 4,096 ≈ 16.67` ticks/frame) with per-note
  duration countdown (`(dur * 245) >> 12` frames).
- **Exact 73-entry semitone LUT** (`-36..=+36`) and **100-entry cent LUT** (`0..100`)
  in 4.12 fixed-point arithmetic.
- **24-voice PS1 SPU allocation** with linear attack, linear-decrease sustain/release
  ADSR programming, linear stereo pan law, and per-instrument hardware reverb send.
- **10 PlayStation 1 SPU hardware reverb presets** with RAM-overlap guarding.
- Per-sequence voice-volume fade-out, track mute/solo masks, `TrackSnapshot`,
  `reset()`, and `render_samples` / `render_frames` / `render_f32_planar` / `render_f32_interleaved`.

## Quick Example

```rust
use libzsnd::{RenderConfig, ZsndBank, ZsndPlayer};

// Build a minimal synthetic ZSNDPSX bank with 1 instrument, 1 looping ADPCM waveform, and 1 ZTRK track.
let mut adpcm = [0u8; 16];
adpcm[1] = 0x03; // loop end + loop repeat
for (i, b) in adpcm[2..].iter_mut().enumerate() {
    *b = if i % 2 == 0 { 0x74 } else { 0x9B };
}
let wave = adpcm.repeat(8);

// ZTRK: NoteOn (dt=0, dur=200, note=60, vel=127), then Meta EndOfTrack (dt=200).
let ztrk: &[u8] = &[
    b'Z', b'T', b'R', b'K',
    0x01, 200, 60, 127,       // opcode 0x00, timing 1 (dt=0, dur8=200)
    0x18 | 3, 200, 1, 0,      // opcode 0x18, timing 3 (dt8=200, dur=0), Meta EOT
];

let off0 = 72usize;
let off1 = off0 + 20;
let off2 = off1 + 12;
let off3 = off2 + 8;
let off4 = off3;
let off5 = off4 + 16;
let off6 = off5;
let dir_end = off6 + ztrk.len();
let wave_off = (dir_end + 15) & !15;
let total = wave_off + wave.len();

let mut buf = vec![0u8; total];
buf[0..8].copy_from_slice(b"ZSNDPSX ");
buf[8..12].copy_from_slice(&(total as u32).to_le_bytes());
buf[12..16].copy_from_slice(&(dir_end as u32).to_le_bytes());
let secs = [
    (1u32, off0 as u32), (1, off1 as u32), (1, off2 as u32),
    (0, off3 as u32), (1, off4 as u32), (0, off5 as u32), (0, off6 as u32),
];
for (i, (c, o)) in secs.iter().enumerate() {
    buf[16 + i * 8..20 + i * 8].copy_from_slice(&c.to_le_bytes());
    buf[20 + i * 8..24 + i * 8].copy_from_slice(&o.to_le_bytes());
}
// Instrument 0: sample=0, pitch_scale=0x1000, vol=127, pan=0, ar=0, dr=0, sr=127, rr=8, sl=15.
buf[off0 + 2..off0 + 4].copy_from_slice(&0x1000u16.to_le_bytes());
buf[off0 + 4] = 127;
buf[off0 + 8] = 127;
buf[off0 + 9] = 8;
buf[off0 + 10] = 15;
// Sample 0: waveform=0, base_pitch=0x1000.
buf[off1 + 2..off1 + 4].copy_from_slice(&0x1000u16.to_le_bytes());
// Waveform 0 extent.
buf[off2..off2 + 4].copy_from_slice(&(wave_off as u32).to_le_bytes());
buf[off2 + 4..off2 + 8].copy_from_slice(&(wave.len() as u32).to_le_bytes());
// Track 0: vol=127, pan=0, inst=0, keymap=0xFF, ztrk_offset=off6.
buf[off4] = 127;
buf[off4 + 2] = 0;
buf[off4 + 3] = 0xFF;
buf[off4 + 8..off4 + 12].copy_from_slice(&(off6 as u32).to_le_bytes());
buf[off6..dir_end].copy_from_slice(ztrk);
buf[wave_off..total].copy_from_slice(&wave);

let bank = ZsndBank::parse(&buf).unwrap();
let mut cfg = RenderConfig::default();
cfg.tail_seconds = 0.05;
cfg.max_seconds = 1.0;
let mut player = ZsndPlayer::new(bank, cfg).unwrap();
let rendered = player.render_all().unwrap();
assert!(rendered.samples.iter().any(|&s| s != 0));
```

## License

Dual-licensed under MIT (`LICENSE-MIT`) or Apache-2.0 (`LICENSE-APACHE`), at your option.
