// SPDX-License-Identifier: MIT OR Apache-2.0

//! `ZSNDPSX ` / `ZTRK` sequencer playback engine driving `libspu2::Device::new_ps1()`.

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use libspu2::registers::{ps1, CONTROL_ENABLE, CONTROL_REVERB, CONTROL_UNMUTE};
use libspu2::{
    Device, EnvelopePhase, StereoI16, VoiceState, PS1_RAM_SIZE, PS1_SAMPLE_RATE, VOICES_PER_CORE,
};

use crate::bank::{InstrumentEntry, ZsndBank, ZsndUpload};
use crate::reverb::{ReverbParams, ReverbPreset};
use crate::sequence::ZtrkCommand;
use crate::{Error, Result};

/// Hardware frame tick rate of the `ZTRK` sequencer (`60` Hz VSync).
pub const ZSND_TICK_RATE_HZ: u32 = 60;

/// Default 20.12 fixed-point `ZTRK` ticks advanced per 60 Hz frame (`0x3E8000 / 60 = 68_266`).
///
/// Corresponds to 1,000 `ZTRK` ticks/second (1 ms per tick).
pub const DEFAULT_TICKS_PER_FRAME_FP12: u32 = 0x003E_8000 / ZSND_TICK_RATE_HZ;

/// Default 20.12 fixed-point duration multiplier converting `ZTRK` ticks to 60 Hz frames
/// (`(60 << 12) / 1000 = 245`).
pub const DEFAULT_DUR_SCALE_FP12: u32 = (ZSND_TICK_RATE_HZ << 12) / 1000;

/// 73-entry 4.12 fixed-point semitone pitch multiplier LUT for offsets `-36..=+36` semitones.
///
/// Index `36` (`0` semitones) is `0x1000` (`1.0x`), index `0` (`-36` semitones) is `0x0200`
/// (`0.125x`), and index `72` (`+36` semitones) is `0x8000` (`8.0x`).
pub const SEMITONE_LUT: [u16; 73] = [
    0x0200, 0x021E, 0x023E, 0x0260, 0x0285, 0x02AB, 0x02D4, 0x02FF, 0x032C, 0x035D, 0x0390,
    0x03C6, 0x0400, 0x043C, 0x047D, 0x04C1, 0x050A, 0x0556, 0x05A8, 0x05FE, 0x0659, 0x06BA,
    0x0720, 0x078D, 0x0800, 0x0879, 0x08FA, 0x0983, 0x0A14, 0x0AAD, 0x0B50, 0x0BFC, 0x0CB2,
    0x0D74, 0x0E41, 0x0F1A, 0x1000, 0x10F3, 0x11F5, 0x1306, 0x1428, 0x155B, 0x16A0, 0x17F9,
    0x1965, 0x1AE8, 0x1C82, 0x1E34, 0x2000, 0x21E7, 0x23EB, 0x260D, 0x2851, 0x2AB7, 0x2D41,
    0x2FF2, 0x32CB, 0x35D1, 0x3904, 0x3C68, 0x4000, 0x43CE, 0x47D6, 0x4C1B, 0x50A2, 0x556E,
    0x5A82, 0x5FE4, 0x6597, 0x6BA2, 0x7208, 0x78D0, 0x8000,
];

/// 100-entry 4.12 fixed-point cent pitch multiplier LUT for `0..100` cents (`0x1000..=0x10F1`).
pub const CENT_LUT: [u16; 100] = [
    0x1000, 0x1002, 0x1004, 0x1007, 0x1009, 0x100B, 0x100E, 0x1010, 0x1012, 0x1015, 0x1017,
    0x101A, 0x101C, 0x101E, 0x1021, 0x1023, 0x1026, 0x1028, 0x102A, 0x102D, 0x102F, 0x1031,
    0x1034, 0x1036, 0x1039, 0x103B, 0x103D, 0x1040, 0x1042, 0x1045, 0x1047, 0x104A, 0x104C,
    0x104E, 0x1051, 0x1053, 0x1056, 0x1058, 0x105A, 0x105D, 0x105F, 0x1062, 0x1064, 0x1067,
    0x1069, 0x106B, 0x106E, 0x1070, 0x1073, 0x1075, 0x1078, 0x107A, 0x107C, 0x107F, 0x1081,
    0x1084, 0x1086, 0x1089, 0x108B, 0x108D, 0x1090, 0x1092, 0x1095, 0x1097, 0x109A, 0x109C,
    0x109F, 0x10A1, 0x10A4, 0x10A6, 0x10A9, 0x10AB, 0x10AD, 0x10B0, 0x10B2, 0x10B5, 0x10B7,
    0x10BA, 0x10BC, 0x10BF, 0x10C1, 0x10C4, 0x10C6, 0x10C9, 0x10CB, 0x10CE, 0x10D0, 0x10D3,
    0x10D5, 0x10D8, 0x10DA, 0x10DD, 0x10DF, 0x10E2, 0x10E4, 0x10E7, 0x10E9, 0x10EC, 0x10EE,
    0x10F1,
];

/// Computes the PS1 SPU `VP_PITCH` register value from sample `base_pitch`, instrument
/// `pitch_scale` (4.12 fixed point), and a signed pitch offset in `cents` (`100` = 1 semitone).
#[inline]
#[must_use]
pub fn compute_pitch(base_pitch: u16, pitch_scale: u16, cents: i16) -> u16 {
    let mut pitch = ((u32::from(base_pitch) * u32::from(pitch_scale)) >> 12) as u16;
    if cents != 0 {
        let mut semis = i32::from(cents) / 100;
        let mut rem = i32::from(cents) % 100;
        if rem < 0 {
            rem += 100;
            semis -= 1;
        }
        let clamped = semis.clamp(-36, 36);
        let semi_mul = u32::from(SEMITONE_LUT[(clamped + 36) as usize]);
        let cent_mul = u32::from(CENT_LUT[rem as usize]);
        let p1 = ((u32::from(pitch) * semi_mul) >> 12) & 0xFFFF;
        pitch = ((p1 * cent_mul) >> 12) as u16;
    }
    pitch
}

/// Computes stereo PS1 SPU `(VOLL, VOLR)` registers matching the `ZSNDPSX ` linear pan law.
#[inline]
fn compute_stereo_vol(
    note_vel: u8,
    track_vol: u8,
    track_expr: u8,
    inst_vol: u8,
    inst_pan: i8,
    track_pan: i8,
    seq_vol_fp16: u32,
) -> (u16, u16) {
    let v1 = ((u32::from(note_vel) * u32::from(track_vol)) >> 7) & 0xFF;
    let v2 = ((v1 * u32::from(track_expr)) >> 7) & 0xFF;
    let v3 = ((v2 * u32::from(inst_vol)) >> 7) & 0xFF;
    let seq_vol = (seq_vol_fp16 >> 16).min(127);
    let vol = (v3 * seq_vol) / 127;

    let pan = (i32::from(inst_pan) + i32::from(track_pan)).clamp(-127, 127);
    let (left, right) = if pan < 0 {
        (vol, ((vol * (pan + 127) as u32) >> 7) & 0xFF)
    } else if pan > 0 {
        (((vol * (127 - pan) as u32) >> 7) & 0xFF, vol)
    } else {
        (vol, vol)
    };
    (((left << 7) as u16) & 0x7FFF, ((right << 7) as u16) & 0x7FFF)
}

/// Configuration for [`ZsndPlayer`] rendering and hardware-faithful fade-out.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderConfig {
    /// Full sequence loops to play before fade-out (`0` = play once, then tail).
    pub target_loops: u32,
    /// Per-sequence voice-volume fade-out duration in seconds (default `8.0`).
    pub fade_seconds: f64,
    /// Post-fade release / reverb decay tail in seconds (default `2.0`).
    pub tail_seconds: f64,
    /// Hard safety ceiling on total rendered duration in seconds (default `300.0`).
    pub max_seconds: f64,
    /// Output PCM sample rate in Hz (default `44100`, PS1 SPU native rate).
    pub sample_rate: u32,
    /// Whether SPU reverb master write is enabled (default `true`).
    pub reverb_enabled: bool,
    /// Fixed PS1 SPU master volume (`MVOLL`/`MVOLR`, default `0x3FFF`). Never modified by fade-out.
    pub master_volume: u16,
    /// Hardware reverb preset programmed at startup (default [`ReverbPreset::Off`]).
    pub reverb_preset: ReverbPreset,
    /// SPU reverb return depth (`EVOLL`/`EVOLR`, default `0x2000`).
    pub reverb_depth: i16,
    /// Whether End-of-Track (`Meta { kind: 1 }`) loops back to the start of the track (default `false`).
    pub loop_on_eot: bool,
}

impl RenderConfig {
    /// Returns the standard BGM playback configuration (2 loops, 8 s linear fade, 2 s tail, 44.1 kHz).
    #[inline]
    #[must_use]
    pub const fn bgm_default() -> Self {
        Self {
            target_loops: 2,
            fade_seconds: 8.0,
            tail_seconds: 2.0,
            max_seconds: 300.0,
            sample_rate: PS1_SAMPLE_RATE,
            reverb_enabled: true,
            master_volume: 0x3FFF,
            reverb_preset: ReverbPreset::Off,
            reverb_depth: 0x2000,
            loop_on_eot: false,
        }
    }
}

impl Default for RenderConfig {
    fn default() -> Self {
        Self::bgm_default()
    }
}

/// Summary and interleaved stereo PCM returned by [`ZsndPlayer::render_all`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderResult {
    /// Rendered interleaved stereo 16-bit PCM (`[L0, R0, L1, R1, ...]`).
    pub samples: Vec<i16>,
    /// Total number of stereo frames rendered (`samples.len() / 2`).
    pub frames_rendered: u64,
    /// Number of completed sequence loops observed during playback.
    pub loops_completed: u32,
    /// `true` if playback completed a fade-out cycle.
    pub faded_out: bool,
    /// `true` if all tracks halted naturally before hitting `max_seconds`.
    pub reached_end: bool,
}

/// Read-only runtime snapshot of a `ZTRK` sequence track.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrackSnapshot {
    /// Whether this track is still actively stepping events.
    pub active: bool,
    /// Whether this track is currently muted (via mute mask or solo mask).
    pub muted: bool,
    /// Current Section 0 instrument index (`None` if unset / keymap-only).
    pub instrument: Option<u8>,
    /// Current Section 6 keymap index (`None` if unset).
    pub keymap: Option<u8>,
    /// Track base volume (`0..=127`).
    pub volume: u8,
    /// Track expression / sub-volume (`CC 0`, `0..=127`).
    pub expression: u8,
    /// Track signed pan (`CC 1`, `-127..=+127`).
    pub pan: i8,
    /// Most recent hardware voice triggered by this track, if any.
    pub voice: Option<usize>,
    /// Most recent note number triggered on this track, if any.
    pub note: Option<u8>,
    /// Most recently computed PS1 SPU `VP_PITCH` register value.
    pub pitch: u16,
    /// Live hardware voice state from `libspu2`, if a hardware voice is assigned.
    pub voice_state: Option<VoiceState>,
}

#[derive(Debug, Clone)]
struct TrackRuntime {
    event_index: usize,
    /// Remaining 20.12 fixed-point ticks until `events[event_index]` fires.
    wait_fp12: u32,
    volume: u8,
    expression: u8,
    pan: i8,
    last_velocity: u8,
    instrument: Option<u8>,
    keymap: Option<u8>,
    last_note: Option<u8>,
    last_pitch: u16,
    finished: bool,
}

#[derive(Debug, Clone, Copy)]
struct ActiveVoice {
    track_index: usize,
    instrument: InstrumentEntry,
    velocity: u8,
    remaining_frames: u32,
    released: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlayPhase {
    Playing,
    Fading,
    Tail,
    Finished,
}

/// PlayStation 1 `ZSNDPSX ` / `ZTRK` music player driving [`libspu2::Device`] in PS1 SPU mode.
pub struct ZsndPlayer {
    bank: ZsndBank,
    config: RenderConfig,
    device: Device,
    upload: ZsndUpload,
    tracks: Vec<TrackRuntime>,
    voices: [Option<ActiveVoice>; VOICES_PER_CORE],
    voice_cursor: usize,
    eon_mask: u32,
    eon_dirty: bool,
    mute_mask: u64,
    solo_mask: u64,
    reverb_active: bool,
    sample_accum_num: u64,
    samples_per_tick_num: u64,
    samples_per_tick_den: u64,
    sequence_volume_fp16: u32,
    initial_sequence_volume_fp16: u32,
    fade_step_fp16: u32,
    fade_elapsed_60hz: u32,
    fade_total_60hz: u32,
    tail_frames_remaining: u64,
    max_frames: u64,
    frames_rendered: u64,
    loops_completed: u32,
    faded_out: bool,
    reached_end: bool,
    phase: PlayPhase,
}

impl fmt::Debug for ZsndPlayer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ZsndPlayer")
            .field("tracks", &self.tracks.len())
            .field("instruments", &self.bank.instruments.len())
            .field("phase", &self.phase)
            .field("frames_rendered", &self.frames_rendered)
            .field("loops_completed", &self.loops_completed)
            .field("reverb_active", &self.reverb_active)
            .finish()
    }
}

impl ZsndPlayer {
    /// Creates a new [`ZsndPlayer`], uploads `bank`'s waveforms to a fresh [`Device::new_ps1`],
    /// programs the configured PS1 SPU reverb preset, and initializes all `ZTRK` tracks.
    pub fn new(bank: ZsndBank, config: RenderConfig) -> Result<Self> {
        if config.sample_rate == 0 {
            return Err(Error::InvalidArgument("sample_rate must be non-zero"));
        }
        if config.fade_seconds < 0.0 || !config.fade_seconds.is_finite() {
            return Err(Error::InvalidArgument(
                "fade_seconds must be non-negative and finite",
            ));
        }
        if config.tail_seconds < 0.0 || !config.tail_seconds.is_finite() {
            return Err(Error::InvalidArgument(
                "tail_seconds must be non-negative and finite",
            ));
        }
        if config.max_seconds <= 0.0 || !config.max_seconds.is_finite() {
            return Err(Error::InvalidArgument(
                "max_seconds must be positive and finite",
            ));
        }

        let mut device = Device::new_ps1();
        if config.sample_rate != PS1_SAMPLE_RATE {
            device.set_output_sample_rate(config.sample_rate)?;
        }
        let upload = bank.upload_to_spu(&mut device)?;

        let fade_total_60hz = ((config.fade_seconds * 60.0) + 0.5) as u32;
        let max_frames = (config.max_seconds * f64::from(config.sample_rate)) as u64;
        let initial_sequence_volume_fp16: u32 = 127 << 16;
        let fade_step_fp16 = initial_sequence_volume_fp16
            .checked_div(fade_total_60hz)
            .map_or(initial_sequence_volume_fp16, |step| step.max(1));

        let mut player = Self {
            bank,
            config,
            device,
            upload,
            tracks: Vec::new(),
            voices: [None; VOICES_PER_CORE],
            voice_cursor: 0,
            eon_mask: 0,
            eon_dirty: false,
            mute_mask: 0,
            solo_mask: 0,
            reverb_active: false,
            sample_accum_num: 0,
            samples_per_tick_num: u64::from(config.sample_rate),
            samples_per_tick_den: u64::from(ZSND_TICK_RATE_HZ),
            sequence_volume_fp16: initial_sequence_volume_fp16,
            initial_sequence_volume_fp16,
            fade_step_fp16,
            fade_elapsed_60hz: 0,
            fade_total_60hz,
            tail_frames_remaining: 0,
            max_frames,
            frames_rendered: 0,
            loops_completed: 0,
            faded_out: false,
            reached_end: false,
            phase: PlayPhase::Playing,
        };
        player.reset_tracks();
        player.init_spu()?;
        Ok(player)
    }

    /// Resets playback state, tracks, and the underlying PS1 SPU device back to
    /// the start of the bank for bit-identical replay.
    pub fn reset(&mut self) -> Result<()> {
        let mut device = Device::new_ps1();
        if self.config.sample_rate != PS1_SAMPLE_RATE {
            device.set_output_sample_rate(self.config.sample_rate)?;
        }
        self.upload = self.bank.upload_to_spu(&mut device)?;
        self.device = device;

        self.voices = [None; VOICES_PER_CORE];
        self.voice_cursor = 0;
        self.eon_mask = 0;
        self.eon_dirty = false;
        self.sample_accum_num = 0;
        self.sequence_volume_fp16 = self.initial_sequence_volume_fp16;
        self.fade_elapsed_60hz = 0;
        self.tail_frames_remaining = 0;
        self.frames_rendered = 0;
        self.loops_completed = 0;
        self.faded_out = false;
        self.reached_end = false;
        self.phase = PlayPhase::Playing;
        self.reset_tracks();
        self.init_spu()
    }

    fn reset_tracks(&mut self) {
        self.tracks = self
            .bank
            .track_entries
            .iter()
            .zip(self.bank.tracks.iter())
            .map(|(entry, track)| {
                let first_wait = track
                    .events
                    .first()
                    .map_or(0, |ev| ev.delta_ticks.saturating_mul(1 << 12));
                TrackRuntime {
                    event_index: 0,
                    wait_fp12: first_wait,
                    volume: entry.volume,
                    expression: 0x7F,
                    pan: entry.pan,
                    last_velocity: 0x7F,
                    instrument: (entry.instrument_index != 0xFF)
                        .then_some(entry.instrument_index),
                    keymap: (entry.keymap_index != 0xFF).then_some(entry.keymap_index),
                    last_note: None,
                    last_pitch: 0x1000,
                    finished: track.events.is_empty(),
                }
            })
            .collect();

        if self.tracks.is_empty() || self.tracks.iter().all(|t| t.finished) {
            self.reached_end = true;
            self.phase = PlayPhase::Finished;
        }
    }

    fn init_spu(&mut self) -> Result<()> {
        let preset = self.config.reverb_preset;
        let work_size = preset.work_area_size() as usize;
        let bank_end = self.upload.end_addr as usize;
        let work_start = PS1_RAM_SIZE.saturating_sub(work_size) & !7;
        self.reverb_active = self.config.reverb_enabled
            && preset != ReverbPreset::Off
            && work_size > 0
            && work_start >= bank_end;
        let params = if self.reverb_active {
            preset.params()
        } else {
            ReverbParams::ZERO
        };
        let regs = params.to_ps1_registers();
        for (idx, &word) in regs.iter().enumerate() {
            self.device
                .write_ps1_register(ps1::RVB_BASE + (idx as u32) * 2, word)?;
        }
        let work_addr_reg = if self.reverb_active {
            (work_start >> 3) as u16
        } else {
            ((PS1_RAM_SIZE - 8) >> 3) as u16
        };
        self.device
            .write_ps1_register(ps1::RVB_WORK_ADDR, work_addr_reg)?;

        let mut cnt = CONTROL_ENABLE | CONTROL_UNMUTE;
        if self.reverb_active {
            cnt |= CONTROL_REVERB;
        }
        self.device.write_ps1_register(ps1::SPUCNT, cnt)?;
        self.device
            .write_ps1_register(ps1::MVOLL, self.config.master_volume & 0x7FFF)?;
        self.device
            .write_ps1_register(ps1::MVOLR, self.config.master_volume & 0x7FFF)?;
        let depth = if self.reverb_active {
            self.config.reverb_depth
        } else {
            0
        };
        self.device.write_ps1_register(ps1::EVOLL, depth as u16)?;
        self.device.write_ps1_register(ps1::EVOLR, depth as u16)?;
        Ok(())
    }

    /// Returns a read-only reference to the underlying [`libspu2::Device`].
    #[inline]
    #[must_use]
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Returns a read-only reference to the loaded [`ZsndBank`].
    #[inline]
    #[must_use]
    pub fn bank(&self) -> &ZsndBank {
        &self.bank
    }

    /// Returns the active [`RenderConfig`].
    #[inline]
    #[must_use]
    pub fn config(&self) -> RenderConfig {
        self.config
    }

    /// Returns the number of sequence tracks in the bank.
    #[inline]
    #[must_use]
    pub fn track_count(&self) -> usize {
        self.tracks.len()
    }

    /// Returns `true` once playback (including fade-out and tail) has finished.
    #[inline]
    #[must_use]
    pub fn is_finished(&self) -> bool {
        self.phase == PlayPhase::Finished
    }

    /// Returns `true` while the player is actively ramping down during fade-out.
    #[inline]
    #[must_use]
    pub fn is_fading(&self) -> bool {
        self.phase == PlayPhase::Fading
    }

    /// Returns the elapsed playback time in seconds (`frames_rendered / sample_rate`).
    #[inline]
    #[must_use]
    pub fn elapsed_seconds(&self) -> f64 {
        (self.frames_rendered as f64) / f64::from(self.config.sample_rate)
    }

    /// Returns the number of completed sequence loops observed so far.
    #[inline]
    #[must_use]
    pub fn loops_completed(&self) -> u32 {
        self.loops_completed
    }

    /// Returns the cumulative number of stereo frames rendered so far.
    #[inline]
    #[must_use]
    pub fn frames_rendered(&self) -> u64 {
        self.frames_rendered
    }

    /// Mutes or unmutes a single track (`0..64`).
    pub fn set_track_muted(&mut self, track: usize, muted: bool) {
        if track >= 64 {
            return;
        }
        let bit = 1u64 << track;
        if muted {
            self.mute_mask |= bit;
        } else {
            self.mute_mask &= !bit;
        }
        self.refresh_track_voices(track);
    }

    /// Replaces the track mute bitmask (bit `i` = track `i` muted).
    pub fn set_mute_mask(&mut self, mask: u64) {
        self.mute_mask = mask;
        for t in 0..self.tracks.len().min(64) {
            self.refresh_track_voices(t);
        }
    }

    /// Returns the current track mute bitmask.
    #[inline]
    #[must_use]
    pub const fn mute_mask(&self) -> u64 {
        self.mute_mask
    }

    /// Sets the track solo bitmask (`0` disables solo; non-zero mutes all tracks not in `mask`).
    pub fn set_solo_mask(&mut self, mask: u64) {
        self.solo_mask = mask;
        for t in 0..self.tracks.len().min(64) {
            self.refresh_track_voices(t);
        }
    }

    /// Returns the current track solo bitmask.
    #[inline]
    #[must_use]
    pub const fn solo_mask(&self) -> u64 {
        self.solo_mask
    }

    #[inline]
    const fn is_track_effectively_muted(&self, track: usize) -> bool {
        if track >= 64 {
            return false;
        }
        let bit = 1u64 << track;
        if (self.mute_mask & bit) != 0 {
            return true;
        }
        self.solo_mask != 0 && (self.solo_mask & bit) == 0
    }

    /// Returns a snapshot of `track`'s current state, or `None` if out of range.
    #[must_use]
    pub fn track_snapshot(&self, track: usize) -> Option<TrackSnapshot> {
        let tr = self.tracks.get(track)?;
        let voice = self
            .voices
            .iter()
            .position(|v| v.is_some_and(|a| a.track_index == track && !a.released));
        let voice_state = voice.and_then(|v| self.device.inspect_voice(0, v).ok());
        Some(TrackSnapshot {
            active: !tr.finished,
            muted: self.is_track_effectively_muted(track),
            instrument: tr.instrument,
            keymap: tr.keymap,
            volume: tr.volume,
            expression: tr.expression,
            pan: tr.pan,
            voice,
            note: tr.last_note,
            pitch: tr.last_pitch,
            voice_state,
        })
    }

    /// Renders up to `out.len()` stereo frames into `out`, returning the number of
    /// stereo frames actually produced (which may be less than `out.len()` once finished).
    pub fn render_samples(&mut self, out: &mut [StereoI16]) -> Result<usize> {
        let mut written = 0usize;
        while written < out.len() && self.phase != PlayPhase::Finished {
            if self.frames_rendered >= self.max_frames {
                self.phase = PlayPhase::Finished;
                break;
            }
            if self.sample_accum_num < self.samples_per_tick_den {
                self.tick_60hz()?;
                self.sample_accum_num += self.samples_per_tick_num;
                if self.phase == PlayPhase::Finished {
                    break;
                }
            }

            let frames_until_tick =
                (self.sample_accum_num / self.samples_per_tick_den).max(1) as usize;
            let remaining_max = (self.max_frames - self.frames_rendered) as usize;
            let mut chunk = (out.len() - written)
                .min(frames_until_tick)
                .min(remaining_max);
            if self.phase == PlayPhase::Tail {
                chunk = chunk.min(self.tail_frames_remaining as usize);
                if chunk == 0 {
                    self.phase = PlayPhase::Finished;
                    break;
                }
            }

            let mut remaining_chunk = chunk;
            let mut tmp = [0i16; 1024];
            while remaining_chunk > 0 {
                let sub = remaining_chunk.min(tmp.len() / 2);
                self.device.render_native(&mut tmp[..sub * 2]);
                for i in 0..sub {
                    out[written + i] = StereoI16 {
                        left: tmp[i * 2],
                        right: tmp[i * 2 + 1],
                    };
                }
                written += sub;
                remaining_chunk -= sub;
            }
            self.frames_rendered += chunk as u64;
            self.sample_accum_num = self
                .sample_accum_num
                .saturating_sub((chunk as u64) * self.samples_per_tick_den);
            if self.phase == PlayPhase::Tail {
                self.tail_frames_remaining = self.tail_frames_remaining.saturating_sub(chunk as u64);
                if self.tail_frames_remaining == 0 {
                    self.phase = PlayPhase::Finished;
                }
            }
        }
        Ok(written)
    }

    /// Renders stereo audio into separate left and right `f32` buffers normalized to `[-1.0, 1.0]`.
    pub fn render_f32_planar(&mut self, left: &mut [f32], right: &mut [f32]) -> Result<usize> {
        let frames = left.len().min(right.len());
        let mut scratch = vec![StereoI16::default(); frames];
        let rendered = self.render_samples(&mut scratch)?;
        const SCALE: f32 = 1.0 / 32768.0;
        for i in 0..rendered {
            left[i] = f32::from(scratch[i].left) * SCALE;
            right[i] = f32::from(scratch[i].right) * SCALE;
        }
        Ok(rendered)
    }

    /// Renders stereo audio into an interleaved `f32` buffer (`[L0, R0, L1, R1, ...]`).
    pub fn render_f32_interleaved(&mut self, out: &mut [f32]) -> Result<usize> {
        let frames = out.len() / 2;
        let mut scratch = vec![StereoI16::default(); frames];
        let rendered = self.render_samples(&mut scratch)?;
        const SCALE: f32 = 1.0 / 32768.0;
        for i in 0..rendered {
            out[i * 2] = f32::from(scratch[i].left) * SCALE;
            out[i * 2 + 1] = f32::from(scratch[i].right) * SCALE;
        }
        Ok(rendered)
    }

    /// Renders the entire song according to [`RenderConfig`] and returns interleaved `i16` PCM.
    pub fn render_all(&mut self) -> Result<RenderResult> {
        let mut samples = Vec::new();
        let mut block = [StereoI16::default(); 512];
        while !self.is_finished() {
            let n = self.render_samples(&mut block)?;
            if n == 0 {
                break;
            }
            samples.reserve(n * 2);
            for s in &block[..n] {
                samples.push(s.left);
                samples.push(s.right);
            }
        }
        Ok(RenderResult {
            samples,
            frames_rendered: self.frames_rendered,
            loops_completed: self.loops_completed,
            faded_out: self.faded_out,
            reached_end: self.reached_end,
        })
    }

    fn tick_60hz(&mut self) -> Result<()> {
        // 1. Reclaim finished SPU voices and decrement active note durations.
        let mut koff_mask = 0u32;
        for v in 0..VOICES_PER_CORE {
            if let Some(mut active) = self.voices[v] {
                if active.released {
                    let is_off = self
                        .device
                        .inspect_voice(0, v)
                        .map_or(true, |st| st.envelope_phase == EnvelopePhase::Stopped);
                    if is_off {
                        self.voices[v] = None;
                    }
                } else {
                    active.remaining_frames = active.remaining_frames.saturating_sub(1);
                    if active.remaining_frames == 0 {
                        active.released = true;
                        koff_mask |= 1u32 << v;
                    }
                    self.voices[v] = Some(active);
                }
            }
        }
        if koff_mask != 0 {
            self.write_koff(koff_mask)?;
        }

        // 2. Step sequence tracks during Playing / Fading phases.
        if matches!(self.phase, PlayPhase::Playing | PlayPhase::Fading) {
            let mut kon_mask = 0u32;
            let mut loop_wrapped = false;
            let track_count = self.tracks.len();

            for ti in 0..track_count {
                if self.tracks[ti].finished {
                    continue;
                }
                let mut budget = DEFAULT_TICKS_PER_FRAME_FP12;
                let mut guard = 0usize;
                while !self.tracks[ti].finished && self.tracks[ti].wait_fp12 <= budget {
                    guard += 1;
                    if guard > 4096 {
                        break;
                    }
                    budget -= self.tracks[ti].wait_fp12;
                    let ev_idx = self.tracks[ti].event_index;
                    let Some(ev) = self.bank.tracks[ti].events.get(ev_idx).copied() else {
                        self.tracks[ti].finished = true;
                        break;
                    };
                    self.tracks[ti].event_index += 1;

                    let wrapped = self.dispatch_event(ti, ev.duration_ticks, ev.command, &mut kon_mask)?;
                    if wrapped {
                        loop_wrapped = true;
                    }

                    if !self.tracks[ti].finished {
                        if let Some(next_ev) = self.bank.tracks[ti].events.get(self.tracks[ti].event_index) {
                            self.tracks[ti].wait_fp12 = next_ev.delta_ticks.saturating_mul(1 << 12);
                        } else {
                            self.tracks[ti].finished = true;
                        }
                    }
                }
                if !self.tracks[ti].finished {
                    self.tracks[ti].wait_fp12 = self.tracks[ti].wait_fp12.saturating_sub(budget);
                }
            }

            if self.eon_dirty {
                self.device
                    .write_ps1_register(ps1::EON_LO, (self.eon_mask & 0xFFFF) as u16)?;
                self.device
                    .write_ps1_register(ps1::EON_HI, ((self.eon_mask >> 16) & 0xFF) as u16)?;
                self.eon_dirty = false;
            }
            if kon_mask != 0 {
                self.device
                    .write_ps1_register(ps1::KON_LO, (kon_mask & 0xFFFF) as u16)?;
                self.device
                    .write_ps1_register(ps1::KON_HI, ((kon_mask >> 16) & 0xFF) as u16)?;
            }

            if loop_wrapped {
                self.loops_completed = self.loops_completed.saturating_add(1);
                if self.phase == PlayPhase::Playing && self.loops_completed >= self.config.target_loops {
                    self.begin_fade();
                }
            }

            if self.phase == PlayPhase::Playing && self.tracks.iter().all(|t| t.finished) {
                self.reached_end = true;
                self.begin_tail();
            }
        }

        // 3. Step per-sequence voice-volume fade-out at 60 Hz.
        if self.phase == PlayPhase::Fading {
            if self.fade_total_60hz == 0 {
                self.sequence_volume_fp16 = 0;
                self.faded_out = true;
                self.refresh_all_voices();
                self.begin_tail();
            } else {
                self.fade_elapsed_60hz = self.fade_elapsed_60hz.saturating_add(1);
                self.sequence_volume_fp16 =
                    self.sequence_volume_fp16.saturating_sub(self.fade_step_fp16);
                self.refresh_all_voices();
                if self.fade_elapsed_60hz >= self.fade_total_60hz || self.sequence_volume_fp16 == 0 {
                    self.sequence_volume_fp16 = 0;
                    self.faded_out = true;
                    self.begin_tail();
                }
            }
        }

        Ok(())
    }

    fn dispatch_event(
        &mut self,
        track_index: usize,
        duration_ticks: u32,
        command: ZtrkCommand,
        kon_mask: &mut u32,
    ) -> Result<bool> {
        match command {
            ZtrkCommand::NoteOn { note, velocity } => {
                self.tracks[track_index].last_velocity = velocity;
                self.trigger_note(track_index, note, velocity, duration_ticks, kon_mask)?;
                Ok(false)
            }
            ZtrkCommand::NoteOnRunning { note } => {
                let vel = self.tracks[track_index].last_velocity;
                self.trigger_note(track_index, note, vel, duration_ticks, kon_mask)?;
                Ok(false)
            }
            ZtrkCommand::Controller { controller, value } => {
                match controller {
                    0 => {
                        self.tracks[track_index].expression = value;
                        self.refresh_track_voices(track_index);
                    }
                    1 => {
                        self.tracks[track_index].pan = value as i8;
                        self.refresh_track_voices(track_index);
                    }
                    4 => {
                        self.tracks[track_index].instrument = (value != 0xFF).then_some(value);
                    }
                    5 => {
                        self.tracks[track_index].keymap = (value != 0xFF).then_some(value);
                    }
                    _ => {}
                }
                Ok(false)
            }
            ZtrkCommand::Meta { kind, .. } => {
                if kind == 1 {
                    if self.config.loop_on_eot {
                        self.tracks[track_index].event_index = 0;
                        return Ok(true);
                    }
                    self.tracks[track_index].finished = true;
                }
                Ok(false)
            }
            ZtrkCommand::Jump { target_offset } => {
                if let Some(target_idx) = self.bank.tracks[track_index].event_index_for_offset(target_offset) {
                    let wrapped = target_idx <= self.tracks[track_index].event_index;
                    self.tracks[track_index].event_index = target_idx;
                    Ok(wrapped)
                } else {
                    self.tracks[track_index].finished = true;
                    Ok(false)
                }
            }
            ZtrkCommand::Nop { .. } => Ok(false),
        }
    }

    fn trigger_note(
        &mut self,
        track_index: usize,
        note: u8,
        velocity: u8,
        duration_ticks: u32,
        kon_mask: &mut u32,
    ) -> Result<()> {
        let tr = &self.tracks[track_index];
        let (inst_idx, cents) = if let Some(idx) = tr.instrument {
            let cents = ((i32::from(note) - 60) * 100).clamp(i32::from(i16::MIN), i32::from(i16::MAX))
                as i16;
            (idx, cents)
        } else if let Some(km_idx) = tr.keymap {
            let Some(km) = self.bank.keymaps.get(usize::from(km_idx)) else {
                return Ok(());
            };
            let Some(mapped) = km.lookup(note) else {
                return Ok(());
            };
            mapped
        } else {
            return Ok(());
        };

        let Some(inst) = self.bank.instruments.get(usize::from(inst_idx)).copied() else {
            return Ok(());
        };
        let Some(sample) = self.bank.samples.get(usize::from(inst.sample_index)).copied() else {
            return Ok(());
        };
        let Some(&spu_addr) = self
            .upload
            .waveform_addrs
            .get(usize::from(sample.waveform_index))
        else {
            return Ok(());
        };

        let dur_frames = (((u64::from(duration_ticks) * u64::from(DEFAULT_DUR_SCALE_FP12)) >> 12)
            as u32)
            .max(1);
        let pitch = compute_pitch(sample.base_pitch, inst.pitch_scale, cents);
        self.tracks[track_index].last_note = Some(note);
        self.tracks[track_index].last_pitch = pitch;

        let voice = self.allocate_voice();
        let (vol_l, vol_r) = if self.is_track_effectively_muted(track_index) {
            (0, 0)
        } else {
            compute_stereo_vol(
                velocity,
                self.tracks[track_index].volume,
                self.tracks[track_index].expression,
                inst.volume,
                inst.pan,
                self.tracks[track_index].pan,
                self.sequence_volume_fp16,
            )
        };

        let base = (voice as u32) * ps1::VOICE_STRIDE;
        let addr_word = (spu_addr >> 3) as u16;
        self.device.write_ps1_register(base + ps1::V_VOLL, vol_l)?;
        self.device.write_ps1_register(base + ps1::V_VOLR, vol_r)?;
        self.device.write_ps1_register(base + ps1::V_PITCH, pitch)?;
        self.device
            .write_ps1_register(base + ps1::V_START_ADDR, addr_word)?;
        self.device
            .write_ps1_register(base + ps1::V_REPEAT_ADDR, addr_word)?;
        self.device
            .write_ps1_register(base + ps1::V_ADSR1, inst.adsr1())?;
        self.device
            .write_ps1_register(base + ps1::V_ADSR2, inst.adsr2())?;

        let vbit = 1u32 << voice;
        let want_reverb = self.reverb_active && inst.reverb_enabled();
        let new_eon = if want_reverb {
            self.eon_mask | vbit
        } else {
            self.eon_mask & !vbit
        };
        if new_eon != self.eon_mask {
            self.eon_mask = new_eon;
            self.eon_dirty = true;
        }

        self.voices[voice] = Some(ActiveVoice {
            track_index,
            instrument: inst,
            velocity,
            remaining_frames: dur_frames,
            released: false,
        });
        *kon_mask |= vbit;
        Ok(())
    }

    fn allocate_voice(&mut self) -> usize {
        // 1. Prefer a free voice slot starting from the round-robin cursor.
        for offset in 0..VOICES_PER_CORE {
            let v = (self.voice_cursor + offset) % VOICES_PER_CORE;
            if self.voices[v].is_none() {
                self.voice_cursor = (v + 1) % VOICES_PER_CORE;
                return v;
            }
        }
        // 2. Prefer stealing a released voice.
        for offset in 0..VOICES_PER_CORE {
            let v = (self.voice_cursor + offset) % VOICES_PER_CORE;
            if self.voices[v].is_some_and(|a| a.released) {
                self.voice_cursor = (v + 1) % VOICES_PER_CORE;
                return v;
            }
        }
        // 3. Round-robin voice steal.
        let v = self.voice_cursor;
        self.voice_cursor = (v + 1) % VOICES_PER_CORE;
        v
    }

    fn refresh_track_voices(&mut self, track_index: usize) {
        let muted = self.is_track_effectively_muted(track_index);
        let Some(tr) = self.tracks.get(track_index) else {
            return;
        };
        let t_vol = tr.volume;
        let t_expr = tr.expression;
        let t_pan = tr.pan;
        for v in 0..VOICES_PER_CORE {
            if let Some(active) = self.voices[v] {
                if active.track_index == track_index {
                    let (vol_l, vol_r) = if muted {
                        (0, 0)
                    } else {
                        compute_stereo_vol(
                            active.velocity,
                            t_vol,
                            t_expr,
                            active.instrument.volume,
                            active.instrument.pan,
                            t_pan,
                            self.sequence_volume_fp16,
                        )
                    };
                    let base = (v as u32) * ps1::VOICE_STRIDE;
                    let _ = self.device.write_ps1_register(base + ps1::V_VOLL, vol_l);
                    let _ = self.device.write_ps1_register(base + ps1::V_VOLR, vol_r);
                }
            }
        }
    }

    fn refresh_all_voices(&mut self) {
        for ti in 0..self.tracks.len() {
            self.refresh_track_voices(ti);
        }
    }

    fn write_koff(&mut self, mask: u32) -> Result<()> {
        self.device
            .write_ps1_register(ps1::KOFF_LO, (mask & 0xFFFF) as u16)?;
        self.device
            .write_ps1_register(ps1::KOFF_HI, ((mask >> 16) & 0xFF) as u16)?;
        Ok(())
    }

    fn begin_fade(&mut self) {
        if self.config.fade_seconds <= 0.0 || self.fade_total_60hz == 0 {
            self.sequence_volume_fp16 = 0;
            self.faded_out = true;
            self.refresh_all_voices();
            self.begin_tail();
        } else {
            self.phase = PlayPhase::Fading;
        }
    }

    fn begin_tail(&mut self) {
        let tail_frames = (self.config.tail_seconds * f64::from(self.config.sample_rate)) as u64;
        if tail_frames == 0 {
            self.phase = PlayPhase::Finished;
        } else {
            self.tail_frames_remaining = tail_frames;
            self.phase = PlayPhase::Tail;
        }
    }
}
