// SPDX-License-Identifier: MIT OR Apache-2.0

use libzsnd::{
    compute_pitch, detect, Error, InstrumentEntry, RenderConfig, ReverbPreset, ZsndBank,
    ZsndBankView, ZsndPlayer, ZtrkCommand, ZtrkTrack, HEADER_SIZE,
};

fn synth_adpcm_loop(blocks: usize) -> Vec<u8> {
    let mut blk = [0u8; 16];
    blk[1] = 0x03; // loop end + repeat
    for (i, b) in blk[2..].iter_mut().enumerate() {
        *b = if i % 2 == 0 { 0x74 } else { 0x9B };
    }
    blk.repeat(blocks)
}

struct BankBuilder {
    instruments: Vec<[u8; 20]>,
    samples: Vec<[u8; 12]>,
    waveforms: Vec<Vec<u8>>,
    tracks: Vec<(u8, i8, u8, u8, Vec<u8>)>,
    keymaps: Vec<(u8, Vec<(u8, i8)>)>,
}

impl BankBuilder {
    fn new() -> Self {
        Self {
            instruments: Vec::new(),
            samples: Vec::new(),
            waveforms: Vec::new(),
            tracks: Vec::new(),
            keymaps: Vec::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn add_instrument(
        &mut self,
        sample_index: u16,
        pitch_scale: u16,
        volume: u8,
        pan: i8,
        ar: u8,
        dr: u8,
        sr: u8,
        rr: u8,
        sl: u8,
        reverb_disabled: bool,
    ) -> u8 {
        let mut rec = [0u8; 20];
        rec[0..2].copy_from_slice(&sample_index.to_le_bytes());
        rec[2..4].copy_from_slice(&pitch_scale.to_le_bytes());
        rec[4] = volume;
        rec[5] = pan as u8;
        rec[6] = ar;
        rec[7] = dr;
        rec[8] = sr;
        rec[9] = rr;
        rec[10] = sl;
        rec[17] = u8::from(reverb_disabled);
        let idx = self.instruments.len() as u8;
        self.instruments.push(rec);
        idx
    }

    fn add_sample(&mut self, waveform_index: u16, base_pitch: u16) -> u16 {
        let mut rec = [0u8; 12];
        rec[0..2].copy_from_slice(&waveform_index.to_le_bytes());
        rec[2..4].copy_from_slice(&base_pitch.to_le_bytes());
        let idx = self.samples.len() as u16;
        self.samples.push(rec);
        idx
    }

    fn add_waveform(&mut self, bytes: Vec<u8>) -> u16 {
        let idx = self.waveforms.len() as u16;
        self.waveforms.push(bytes);
        idx
    }

    fn add_track(&mut self, vol: u8, pan: i8, inst: u8, keymap: u8, events: Vec<u8>) {
        let mut chunk = Vec::with_capacity(4 + events.len());
        chunk.extend_from_slice(b"ZTRK");
        chunk.extend_from_slice(&events);
        self.tracks.push((vol, pan, inst, keymap, chunk));
    }

    fn add_keymap(&mut self, base_note: u8, entries: Vec<(u8, i8)>) -> u8 {
        let idx = self.keymaps.len() as u8;
        self.keymaps.push((base_note, entries));
        idx
    }

    fn build(&self) -> Vec<u8> {
        let off0 = HEADER_SIZE;
        let off1 = off0 + self.instruments.len() * 20;
        let off2 = off1 + self.samples.len() * 12;
        let off3 = off2 + self.waveforms.len() * 8;
        let off4 = off3;
        let off5 = off4 + self.tracks.len() * 16;
        let off6 = off5;

        let mut cursor = off6 + self.keymaps.len() * 4;
        let mut km_offsets = Vec::with_capacity(self.keymaps.len());
        let mut km_blob = Vec::new();
        for (base_note, entries) in &self.keymaps {
            km_offsets.push(cursor as u32);
            km_blob.push(*base_note);
            km_blob.push(entries.len() as u8);
            km_blob.extend_from_slice(&0u16.to_le_bytes());
            for &(inst, trans) in entries {
                km_blob.push(inst);
                km_blob.push(trans as u8);
            }
            cursor += 4 + entries.len() * 2;
        }

        let mut track_offsets = Vec::with_capacity(self.tracks.len());
        let mut track_blob = Vec::new();
        for (_, _, _, _, chunk) in &self.tracks {
            track_offsets.push(cursor as u32);
            track_blob.extend_from_slice(chunk);
            cursor += chunk.len();
        }
        let dir_size = cursor;

        let wave_start = if self.waveforms.is_empty() {
            dir_size
        } else {
            (dir_size + 15) & !15
        };
        let mut w_cursor = wave_start;
        let mut wf_extents = Vec::with_capacity(self.waveforms.len());
        for wf in &self.waveforms {
            wf_extents.push((w_cursor as u32, wf.len() as u32));
            w_cursor += wf.len();
        }
        let total = w_cursor;

        let mut out = vec![0u8; total];
        out[0..8].copy_from_slice(b"ZSNDPSX ");
        out[8..12].copy_from_slice(&(total as u32).to_le_bytes());
        out[12..16].copy_from_slice(&(dir_size as u32).to_le_bytes());
        let secs = [
            (self.instruments.len() as u32, off0 as u32),
            (self.samples.len() as u32, off1 as u32),
            (self.waveforms.len() as u32, off2 as u32),
            (0u32, off3 as u32),
            (self.tracks.len() as u32, off4 as u32),
            (0u32, off5 as u32),
            (self.keymaps.len() as u32, off6 as u32),
        ];
        for (i, (c, o)) in secs.iter().enumerate() {
            out[16 + i * 8..20 + i * 8].copy_from_slice(&c.to_le_bytes());
            out[20 + i * 8..24 + i * 8].copy_from_slice(&o.to_le_bytes());
        }
        for (i, rec) in self.instruments.iter().enumerate() {
            out[off0 + i * 20..off0 + (i + 1) * 20].copy_from_slice(rec);
        }
        for (i, rec) in self.samples.iter().enumerate() {
            out[off1 + i * 12..off1 + (i + 1) * 12].copy_from_slice(rec);
        }
        for (i, (wo, ws)) in wf_extents.iter().enumerate() {
            out[off2 + i * 8..off2 + i * 8 + 4].copy_from_slice(&wo.to_le_bytes());
            out[off2 + i * 8 + 4..off2 + i * 8 + 8].copy_from_slice(&ws.to_le_bytes());
        }
        for (i, (vol, pan, inst, km, _)) in self.tracks.iter().enumerate() {
            let b = off4 + i * 16;
            out[b] = *vol;
            out[b + 1] = *pan as u8;
            out[b + 2] = *inst;
            out[b + 3] = *km;
            out[b + 8..b + 12].copy_from_slice(&track_offsets[i].to_le_bytes());
        }
        for (i, &ko) in km_offsets.iter().enumerate() {
            out[off6 + i * 4..off6 + (i + 1) * 4].copy_from_slice(&ko.to_le_bytes());
        }
        let km_start = off6 + self.keymaps.len() * 4;
        out[km_start..km_start + km_blob.len()].copy_from_slice(&km_blob);
        let trk_start = km_start + km_blob.len();
        out[trk_start..trk_start + track_blob.len()].copy_from_slice(&track_blob);
        for (i, wf) in self.waveforms.iter().enumerate() {
            let wo = wf_extents[i].0 as usize;
            out[wo..wo + wf.len()].copy_from_slice(wf);
        }
        out
    }
}

#[test]
fn empty_72_byte_bank_parses_and_renders_cleanly() {
    let data = BankBuilder::new().build();
    assert_eq!(data.len(), HEADER_SIZE);
    assert!(detect(&data));
    let view = ZsndBankView::parse(&data).unwrap();
    assert!(view.is_empty_bank());
    assert_eq!(view.instrument_count(), 0);
    assert_eq!(view.track_count(), 0);
    let bank = ZsndBank::parse(&data).unwrap();
    assert!(bank.is_empty_bank());
    let mut player = ZsndPlayer::new(bank, RenderConfig::default()).unwrap();
    assert!(player.is_finished());
    let res = player.render_all().unwrap();
    assert_eq!(res.frames_rendered, 0);
    assert!(res.reached_end);
}

#[test]
fn waveform_only_and_sfx_only_banks_parse() {
    let mut wf_only = BankBuilder::new();
    wf_only.add_waveform(synth_adpcm_loop(4));
    let data = wf_only.build();
    assert!(detect(&data));
    let bank = ZsndBank::parse(&data).unwrap();
    assert_eq!(bank.waveforms.len(), 1);
    assert_eq!(bank.tracks.len(), 0);

    let mut sfx_only = BankBuilder::new();
    let w0 = sfx_only.add_waveform(synth_adpcm_loop(4));
    let s0 = sfx_only.add_sample(w0, 0x1000);
    sfx_only.add_instrument(s0, 0x1000, 127, 0, 0, 0, 127, 8, 15, false);
    let data2 = sfx_only.build();
    assert!(detect(&data2));
    let bank2 = ZsndBank::parse(&data2).unwrap();
    assert_eq!(bank2.instruments.len(), 1);
    assert_eq!(bank2.tracks.len(), 0);
}

#[test]
fn ztrk_all_timing_modes_and_opcodes_decode() {
    let mut raw = Vec::new();
    raw.extend_from_slice(b"ZTRK");
    // timing 0 (dt=0, dur=0): Nop 0x20
    raw.push(0x20);
    // timing 1 (dt=0, dur8=50): NoteOn(60, 100)
    raw.extend_from_slice(&[0x01, 50, 60, 100]);
    // timing 2 (dt=0, dur32=300): NoteOnRunning(64)
    raw.push(0x08 | 2);
    raw.extend_from_slice(&300u32.to_le_bytes());
    raw.push(64);
    // timing 3 (dt8=10, dur=0): Controller(0, 96)
    raw.extend_from_slice(&[0x10 | 3, 10, 0, 96]);
    // timing 4 (dt8=20, dur8=40): NoteOn(67, 120)
    raw.extend_from_slice(&[0x04, 20, 40, 67, 120]);
    // timing 5 (dt8=15, dur32=500): NoteOnRunning(72)
    raw.extend_from_slice(&[0x08 | 5, 15]);
    raw.extend_from_slice(&500u32.to_le_bytes());
    raw.push(72);
    // timing 6 (dt32=1000, dur=0): Jump(0)
    raw.push(0x30 | 6);
    raw.extend_from_slice(&1000u32.to_le_bytes());
    raw.extend_from_slice(&0u32.to_le_bytes());
    // timing 7 (dt32=100, dur32=200): Meta EOT (1, 0)
    raw.push(0x18 | 7);
    raw.extend_from_slice(&100u32.to_le_bytes());
    raw.extend_from_slice(&200u32.to_le_bytes());
    raw.extend_from_slice(&[1, 0]);

    let track = ZtrkTrack::parse(&raw).unwrap();
    assert_eq!(track.events.len(), 8);
    assert_eq!(track.events[0].command, ZtrkCommand::Nop { opcode: 0x20 });
    assert_eq!(track.events[1].duration_ticks, 50);
    assert_eq!(
        track.events[1].command,
        ZtrkCommand::NoteOn {
            note: 60,
            velocity: 100
        }
    );
    assert_eq!(track.events[2].duration_ticks, 300);
    assert_eq!(track.events[2].command, ZtrkCommand::NoteOnRunning { note: 64 });
    assert_eq!(track.events[3].delta_ticks, 10);
    assert_eq!(
        track.events[3].command,
        ZtrkCommand::Controller {
            controller: 0,
            value: 96
        }
    );
    assert_eq!((track.events[4].delta_ticks, track.events[4].duration_ticks), (20, 40));
    assert_eq!((track.events[5].delta_ticks, track.events[5].duration_ticks), (15, 500));
    assert_eq!(track.events[6].delta_ticks, 1000);
    assert_eq!(track.events[6].command, ZtrkCommand::Jump { target_offset: 0 });
    assert_eq!(
        track.events[7].command,
        ZtrkCommand::Meta { kind: 1, arg: 0 }
    );
    assert_eq!(track.event_index_for_offset(0), Some(0));
}

#[test]
fn pitch_and_adsr_match_hardware_formulas() {
    assert_eq!(compute_pitch(0x1000, 0x1000, 0), 0x1000);
    assert_eq!(compute_pitch(0x1000, 0x1000, 1200), 0x2000);
    assert_eq!(compute_pitch(0x1000, 0x1000, -1200), 0x0800);
    assert_eq!(compute_pitch(0x1000, 0x0800, 1200), 0x1000);
    let mid = compute_pitch(0x1000, 0x1000, 50);
    assert!(mid > 0x1000 && mid < 0x10F3);
    let neg_mid = compute_pitch(0x1000, 0x1000, -50);
    assert!(neg_mid > 0x0F1A && neg_mid < 0x1000);
    // Clamping beyond +/-36 semitones never panics.
    assert_eq!(compute_pitch(0x1000, 0x1000, 6000), 0x8000);
    assert_eq!(compute_pitch(0x1000, 0x1000, -6000), 0x0200);

    let inst = InstrumentEntry {
        sample_index: 0,
        pitch_scale: 0x1000,
        volume: 127,
        pan: 0,
        attack_rate: 20,
        decay_rate: 3,
        sustain_rate: 74,
        release_rate: 5,
        sustain_level: 15,
        reverb_flags: 0,
    };
    assert!(inst.reverb_enabled());
    assert_eq!(inst.adsr1(), (20u16 << 8) | (3u16 << 4) | 15u16);
    assert_eq!(inst.adsr2(), 0x4000 | (74u16 << 6) | 5u16);
}

#[test]
fn player_renders_audio_loops_fades_and_resets_deterministically() {
    let mut b = BankBuilder::new();
    let w0 = b.add_waveform(synth_adpcm_loop(8));
    let s0 = b.add_sample(w0, 0x1000);
    let i0 = b.add_instrument(s0, 0x1000, 127, 0, 0, 0, 127, 8, 15, false);
    let km0 = b.add_keymap(60, vec![(i0, 0), (0xFF, 0), (i0, 7)]);

    // Track 0: melodic note + jump loop back to offset 0.
    let mut t0 = Vec::new();
    t0.extend_from_slice(&[0x01, 100, 60, 127]); // NoteOn(60, 127), dur=100
    t0.extend_from_slice(&[0x10 | 3, 50, 0, 100]); // CC 0 expr=100 at dt=50
    t0.extend_from_slice(&[0x10 | 3, 10, 1, 32]); // CC 1 pan=+32 at dt=10
    t0.extend_from_slice(&[0x30 | 3, 60]); // Jump(0) at dt=60
    t0.extend_from_slice(&0u32.to_le_bytes());
    b.add_track(127, 0, i0, 0xFF, t0);

    // Track 1: keymap-driven drum track.
    let mut t1 = Vec::new();
    t1.extend_from_slice(&[0x01, 80, 62, 120]); // note 62 -> keymap (i0, +700 cents)
    t1.extend_from_slice(&[0x18 | 3, 100, 1, 0]); // Meta EOT
    b.add_track(120, -20, 0xFF, km0, t1);

    let data = b.build();
    assert!(detect(&data));
    let bank = ZsndBank::parse(&data).unwrap();
    assert_eq!(bank.keymaps.len(), 1);
    assert_eq!(bank.keymaps[0].lookup(60), Some((0, 0)));
    assert_eq!(bank.keymaps[0].lookup(61), None);
    assert_eq!(bank.keymaps[0].lookup(62), Some((0, 700)));

    let cfg = RenderConfig {
        target_loops: 1,
        fade_seconds: 0.1,
        tail_seconds: 0.05,
        max_seconds: 2.0,
        reverb_preset: ReverbPreset::Room,
        ..RenderConfig::default()
    };
    let mut player = ZsndPlayer::new(bank, cfg).unwrap();
    let res1 = player.render_all().unwrap();
    assert!(res1.samples.iter().any(|&s| s != 0));
    assert_eq!(res1.loops_completed, 1);
    assert!(res1.faded_out);

    // Reset must produce bit-identical output.
    player.reset().unwrap();
    let res2 = player.render_all().unwrap();
    assert_eq!(res1.samples, res2.samples);

    // Planar and interleaved f32 streaming + mute mask.
    player.reset().unwrap();
    player.set_mute_mask(0b11);
    let mut l = [0.0f32; 256];
    let mut r = [0.0f32; 256];
    let n = player.render_f32_planar(&mut l, &mut r).unwrap();
    assert_eq!(n, 256);
    assert!(l.iter().all(|&x| x == 0.0) && r.iter().all(|&x| x == 0.0));
    assert!(player.track_snapshot(0).unwrap().muted);

    let mut inter = [0.0f32; 512];
    player.set_mute_mask(0);
    let n2 = player.render_f32_interleaved(&mut inter).unwrap();
    assert_eq!(n2, 256);
}

#[test]
fn malformed_and_random_inputs_fail_closed() {
    assert!(!detect(&[]));
    assert_eq!(ZsndBankView::parse(&[]).unwrap_err(), Error::UnexpectedEof("ZSNDPSX header"));

    let mut b = BankBuilder::new();
    let w0 = b.add_waveform(synth_adpcm_loop(2));
    let s0 = b.add_sample(w0, 0x1000);
    let i0 = b.add_instrument(s0, 0x1000, 127, 0, 0, 0, 127, 8, 15, false);
    b.add_track(127, 0, i0, 0xFF, vec![0x18, 1, 0]);
    let valid = b.build();
    assert!(detect(&valid));

    // Bad magic
    let mut bad_magic = valid.clone();
    bad_magic[0] = b'X';
    assert!(!detect(&bad_magic));
    assert_eq!(ZsndBankView::parse(&bad_magic).unwrap_err(), Error::InvalidMagic);

    // Wrong file_size
    let mut bad_size = valid.clone();
    bad_size[8] ^= 1;
    assert!(!detect(&bad_size));

    // Corrupt stride count
    let mut bad_stride = valid.clone();
    bad_stride[16..20].copy_from_slice(&99u32.to_le_bytes());
    assert!(!detect(&bad_stride));

    // Corrupt ZTRK magic
    let mut bad_ztrk = valid.clone();
    let ztrk_off = u32::from_le_bytes(bad_ztrk[16 + 4 * 8 + 4..16 + 4 * 8 + 8].try_into().unwrap()) as usize;
    let t_off = u32::from_le_bytes(bad_ztrk[ztrk_off + 8..ztrk_off + 12].try_into().unwrap()) as usize;
    bad_ztrk[t_off] = b'Q';
    assert!(!detect(&bad_ztrk));

    // Truncations
    for cut in [0, 7, 71, 72, valid.len() - 1] {
        assert!(!detect(&valid[..cut]));
    }

    // Deterministic pseudo-random buffers
    for seed in [0x1234_5678u32, 0xDEAD_BEEFu32, 0x0000_0001u32] {
        let mut x = seed;
        let mut buf = vec![0u8; 4096];
        for slot in &mut buf {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *slot = (x & 0xFF) as u8;
        }
        assert!(!detect(&buf));
    }
}
